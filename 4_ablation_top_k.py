import json
import os
import torch
import librosa
import random
from collections import defaultdict
from tqdm import tqdm
import pandas as pd
import numpy as np

from speechbrain.inference.speaker import EncoderClassifier
from sklearn.mixture import GaussianMixture
from sklearn.metrics import roc_auc_score

from analyzer import UniversalPhonemeAnalyzer, RobustProfileDetector
from utils import compute_eer

BACKBONE = "MMS"  # MMS, wav2vec_small, wav2vec_large, xlsr_1b, hubert_xlarge
cuda_index = 0
DEVICE = f"cuda:{cuda_index}"
os.environ["HF_HUB_OFFLINE"] = "1"
# os.environ["all_proxy"] = "http://10.201.142.149:7897"

asv_model = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb",
    run_opts={"device": DEVICE},
)


# 继承你之前的检测器
class HybridPOIDetector(RobustProfileDetector):
    def __init__(self, feature_extractor):
        # 初始化原有的音素检测器
        super().__init__(feature_extractor)
        self.target_gmm = None  # 存储目标人的声纹GMM

    def _extract_embedding(self, wav_path):
        """提取全局 Speaker Embedding"""
        x, _ = librosa.load(wav_path, sr=16000)
        x = torch.from_numpy(x).float()
        # SpeechBrain 自动处理采样率重采样
        embedding = asv_model.encode_batch(x).squeeze()
        return embedding.cpu().numpy()

    def _normalize_asv_scores(self, scores):
        # 1. 调整参数以匹配你的数据分布
        # 根据你提供的 raw_ll，中心点设在 0 附近可能更合适，缩放因子需要加大
        center = -1800
        scale = 100  # 增大 scale 可以让 Sigmoid 曲线更平缓，覆盖更广的 LL 范围

        # 2. 计算 z 值
        z = (scores - center) / scale

        # 3. 数值稳定处理：限制 z 的范围
        # 防止 np.exp(-z) 在 z 为极小的负数时溢出，或在 z 为极大正数时分母变 0
        z = np.clip(z, -500, 500)

        return 1 / (1 + np.exp(-z))

    def fit(self, reference_paths: list, top_k=12, verbose=False):
        """
        注册阶段：同时构建音素画像和声纹中心
        """
        # 1. 运行原有的音素级注册
        super().fit(reference_paths, top_k, verbose)

        # 2. 运行 ASV 注册 (计算 Embedding 质心)
        embeddings = []
        for path in tqdm(reference_paths, desc="enrolling", leave=False):
            emb = self._extract_embedding(path)
            embeddings.append(emb)

        n_comp = 5 if len(embeddings) > 10 else 1
        self.target_gmm = GaussianMixture(
            n_components=n_comp,
            covariance_type='diag',
            reg_covar=1e-4,
            max_iter=200,
            random_state=42
        )
        self.target_gmm.fit(embeddings)

        if verbose:
            print("[*] ASV Profile Built (Centroid computed)")

    def predict(self, test_audio_path, alpha=0.8):
        """
        alpha: 权重系数 (0~1)。
               alpha 越大，越看重音素细节(防伪)；
               alpha 越小，越看重整体音色(认人)。
               建议设为 0.5 - 0.7。
        """
        feats = self.extractor.get_phoneme_features_from_file(test_audio_path)
        if not feats: return 0.5, "Extract Fail"

        # 容器
        l2_scores, l2_weights = [], []
        l3_scores, l3_weights = [], []

        for item in feats:
            char = item['char'].lower()
            vec = item['feature']

            # Level 1 & 2 Check
            if char in self.phoneme_gmms:
                gmm = self.phoneme_gmms[char]
                raw_ll = self._compute_gmm_score(gmm, vec)

                score = self._normalize_scores(raw_ll)
                w = self.phoneme_weights[char]

                l2_scores.append(score)
                l2_weights.append(w)

            # Level 3 Check
            cls_name = None
            if char in self.char_to_class:
                cls_name = self.char_to_class[char]
            else:
                clean_char = ''.join([i for i in char if not i.isdigit()])
                if clean_char in self.char_to_class:
                    cls_name = self.char_to_class[clean_char]

            if cls_name and cls_name in self.broad_class_gmms:
                gmm = self.broad_class_gmms[cls_name]
                raw_ll = self._compute_gmm_score(gmm, vec)
                score = self._normalize_scores(raw_ll)
                w = self.broad_class_weights[cls_name]

                l3_scores.append(score)
                l3_weights.append(w)

        # --- 分级决策 ---
        if len(l2_scores) >= 3:
            phn_score, phn_msg = np.average(l2_scores, weights=l2_weights), "Level 2 (All GMM)"
        elif len(l3_scores) >= 1:
            phn_score, phn_msg = np.average(l3_scores, weights=l3_weights), "Level 3 (Broad GMM)"
        else:
            phn_score, phn_msg = 0.5, "Level 4 (Failure)"

        test_emb = self._extract_embedding(test_audio_path)
        asv_ll = self.target_gmm.score_samples(test_emb.reshape(1, -1))[0]
        asv_score = self._normalize_asv_scores(asv_ll)

        # 4. 融合
        final_score = alpha * phn_score + (1 - alpha) * asv_score
        return final_score, phn_score, f"{phn_msg} + ASV"


def run_poi_specificity_experiment(protocol_path, audio_root, analyzer):
    """
    针对 POI 特异性设计的实验主程序
    protocol 格式: [ref_key, test_key, label, speaker, attack_type]
    label: 1(Bonafide), 0(Spoof)
    """
    # 1. 加载数据
    df = pd.read_csv(protocol_path, sep='\t', names=['ref_key', 'test_key', 'label', 'speaker'], header=0)

    # 建立数据库，方便快速检索
    # spk_db[speaker][label] = list of files
    spk_db = defaultdict(lambda: defaultdict(list))

    # 我们需要先拿到所有的真实语音作为注册和测试源
    all_speakers = df['speaker'].unique()

    for _, row in df.iterrows():
        spk = row['speaker']
        label = int(row['label'])
        test_wav = row['test_key']
        spk_db[spk][label].append(test_wav)

    # 2. 为每个说话人训练 Profile (Enrollment)
    spk_profiles = {}
    print(f"[*] Enrolling {len(all_speakers)} POIs...")
    for spk in tqdm(all_speakers):
        # 挑选注册音频：通常使用该说话人的 Bonafide 音频 (label 1)
        # 这里假设 protocol 中 ref_key 是注册音频，我们取其唯一值
        enroll_files = df[df['speaker'] == spk]['ref_key'].unique()
        enroll_paths = [os.path.join(audio_root, f) for f in enroll_files]
        # print(f"{spk}: {len(enroll_files)}")

        if len(enroll_paths) < 5:
            continue

        detector = HybridPOIDetector(analyzer)
        detector.fit(enroll_paths)
        spk_profiles[spk] = detector

    # 3. 构造测试 Trials
    trials = []
    print(f"[*] Constructing Specificity Trials...")

    for target_spk in all_speakers:
        if target_spk not in spk_profiles: continue

        # A. TG 样本 (Target Genuine): 该人的真话
        for wav in spk_db[target_spk][1]:
            trials.append({
                'target_spk': target_spk,
                'test_wav': wav,
                'actual_label': 1,
                'trial_type': 'TG'
            })

        # # B. TS 样本 (Target Spoof): 该人的假话
        for wav in spk_db[target_spk][0]:
            trials.append({
                'target_spk': target_spk,
                'test_wav': wav,
                'actual_label': 0,
                'trial_type': 'TS'
            })

        # C. IG 样本 (Impostor Genuine): 别人的真话
        # 随机从其他说话人的 label 1 列表中抽样
        other_speakers = [s for s in all_speakers if s != target_spk]
        impostor_count = 0

        # 尝试抽取固定数量的 IG 样本
        num_impostors_per_poi = len(spk_db[target_spk][1])
        max_attempts = num_impostors_per_poi * 2
        attempts = 0
        while impostor_count < num_impostors_per_poi and attempts < max_attempts:
            attempts += 1
            imp_spk = random.choice(other_speakers)
            if not spk_db[imp_spk][1]: continue

            imp_wav = random.choice(spk_db[imp_spk][1])
            trials.append({
                'target_spk': target_spk,
                'test_wav': imp_wav,
                'actual_label': 1,  # 物理标签是真的，但在该 profile 下应被判定为假
                'trial_type': 'IG'
            })
            impostor_count += 1

    # 4. 运行预测
    results = []
    print(f"[*] Scoring {len(trials)} trials...")
    for trial in tqdm(trials):
        detector = spk_profiles[trial['target_spk']]
        test_path = os.path.join(audio_root, trial['test_wav'])

        try:
            fused_score, phn_only_score, msg = detector.predict(test_path)
            if msg == "Extract Fail": continue
        except Exception as e:
            print(e)
            continue

        trial['score'] = fused_score  # 融合分数
        trial['phn_score'] = phn_only_score  # 仅音素分数 (消融项)
        results.append(trial)

    res_df = pd.DataFrame(results,
                          columns=['target_spk', 'test_wav', 'actual_label', 'trial_type', 'score', 'phn_score'])

    # 5. 指标计算与分析
    print("\n" + "=" * 30)
    print(" POI Specificity Report ")
    print("=" * 30)

    # 定义一个辅助函数，用于安全计算 EER 和 AUC
    def safe_compute_metrics(df, label_col, score_col):
        # 必须同时包含两类标签才能计算
        if len(np.unique(df[label_col])) < 2:
            return None, None
        eer, _ = compute_eer(df[score_col], df[label_col])
        auc = roc_auc_score(df[label_col], df[score_col])
        return eer, auc

    metrics = []
    # --- 任务 1: 传统防伪 (TG vs TS) ---
    # 考察模型能否分辨同一人声音的真伪
    task1_df = res_df[res_df['trial_type'].isin(['TG', 'TS'])]
    if not task1_df.empty:
        # A. 计算融合分数 (Fused) 指标
        eer1_fused, _ = compute_eer(task1_df['score'], task1_df['actual_label'])
        auc1_fused = roc_auc_score(task1_df['actual_label'], task1_df['score'])

        # B. 计算仅音素分数 (Phoneme-only) 指标
        eer1_phn, _ = compute_eer(task1_df['phn_score'], task1_df['actual_label'])
        auc1_phn = roc_auc_score(task1_df['actual_label'], task1_df['phn_score'])

        print(f"[1] Spoof Detection (TG vs TS) Ablation Study:")
        print(f"    - [Phoneme-Only] EER: {eer1_phn * 100:.4f}%, AUC: {auc1_phn:.4f}")
        print(f"    - [Fused-Score]  EER: {eer1_fused * 100:.4f}%, AUC: {auc1_fused:.4f}")

        # 记录总体消融结果
        metrics.append({
            'speaker': "ALL", 'task': 'Spoof_Detection_Phn_Only', 'eer': eer1_phn, 'auc': auc1_phn
        })
        metrics.append({
            'speaker': "ALL", 'task': 'Spoof_Detection_Fused', 'eer': eer1_fused, 'auc': auc1_fused
        })

        # 分说话人计算 (仅记录融合分数的结果，若需记录消融项可参照此逻辑扩展)
        for spk, group in task1_df.groupby('target_spk'):
            eer, auc = safe_compute_metrics(group, 'actual_label', 'score')
            if eer is not None:
                metrics.append({
                    'speaker': spk, 'task': 'Spoof_Detection', 'eer': eer, 'auc': auc
                })

    # --- 任务 2: 身份特异性 (TG vs IG) ---
    # 考察模型能否分辨“正确的人”和“错误的人”（尽管两者的语音都是真实的）
    task2_df = res_df[res_df['trial_type'].isin(['TG', 'IG'])].copy()
    if not task2_df.empty:
        task2_df['identity_label'] = task2_df['trial_type'].apply(lambda x: 1 if x == 'TG' else 0)

        # A. 计算融合分数 (Fused) 指标
        eer_fused, _ = compute_eer(task2_df['score'], task2_df['identity_label'])
        auc_fused = roc_auc_score(task2_df['identity_label'], task2_df['score'])

        # B. 计算仅音素分数 (Phoneme-only) 指标
        eer_phn, _ = compute_eer(task2_df['phn_score'], task2_df['identity_label'])
        auc_phn = roc_auc_score(task2_df['identity_label'], task2_df['phn_score'])

        print(f"[2] Impostor Rejection (TG vs IG) Ablation Study:")
        print(f"    - [Phoneme-Only] EER: {eer_phn * 100:.4f}%, AUC: {auc_phn:.4f}")
        print(f"    - [Fused-Score]  EER: {eer_fused * 100:.4f}%, AUC: {auc_fused:.4f}")
        print(f"    - Improvement:  EER {(eer_phn - eer_fused) * 100:.2f}% reduction")

        # 将消融结果存入返回列表
        metrics.append({
            'speaker': "ALL", 'task': 'Impostor_Rejection_Phn_Only', 'eer': eer_phn, 'auc': auc_phn
        })
        metrics.append({
            'speaker': "ALL", 'task': 'Impostor_Rejection_Fused', 'eer': eer_fused, 'auc': auc_fused
        })

    print("=" * 30)
    return metrics


def save_results(results, name):
    with open(name, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    analyzer = UniversalPhonemeAnalyzer(device=DEVICE, feat_model_name=BACKBONE)

    results = run_poi_specificity_experiment(
        protocol_path="../zh_famous_samples/protocol.tsv",
        audio_root="../zh_famous_samples/",
        analyzer=analyzer
    )
    save_results(results, f"results/zh_famous_{BACKBONE}.txt")
    #
    # results = run_poi_specificity_experiment(
    #     protocol_path="./in_the_wild_pairs.tsv",
    #     audio_root="./In-the-Wild/release_in_the_wild",
    #     analyzer=analyzer
    # )
    # save_results(results, f"results/in_the_wild_{BACKBONE}.txt")

    results = run_poi_specificity_experiment(
        protocol_path="./famous_figures_pairs.tsv",
        audio_root="./famous_figures_samples",
        analyzer=analyzer
    )
    save_results(results, f"results/famous_figures_{BACKBONE}.txt")
