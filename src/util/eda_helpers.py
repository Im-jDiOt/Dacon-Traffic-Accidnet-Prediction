from scipy import stats
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def levene(df, feature_name, verbose=True):
	group_0 = df[df['Label'] == 0][feature_name].dropna()
	group_1 = df[df['Label'] == 1][feature_name].dropna()
	alpha = 0.05

	# 2. Levene's test 수행
	W, p_value = stats.levene(group_0, group_1, center='median')

	# 3. 결과 출력 및 해석
	if verbose:
		print(f"--- Levene's Test for {feature_name} ---")
		print(f"검정 통계량 (W): {W:.3f}")
		print(f"p-값 (p-value): {p_value:.3f}")

		if p_value < alpha:
			print("\n✅ 결론: p-값이 0.05보다 작으므로 두 그룹의 분산은 통계적으로 유의하게 다릅니다. (등분산성 위배)")
			print("   ➡️ **Welch's T-test (equal_var=False)**를 사용해야 합니다.")
		else:
			print("\n✅ 결론: p-값이 0.05보다 크므로 두 그룹의 분산이 같다고 볼 수 있습니다. (등분산성 만족)")
			print("   ➡️ **표준 독립 표본 T-test (equal_var=True)**를 사용해도 됩니다.")

	return p_value

def t_test(df, feature_name, leven_res, verbose=True):
	group_0 = df[df['Label'] == 0][feature_name].dropna()
	group_1 = df[df['Label'] == 1][feature_name].dropna()

	# print(f"=={feature} 기본 통계 정보==")
	# print(group_0.describe())
	# print(group_1.describe())

	t_stat, p_value = stats.ttest_ind(group_0, group_1, equal_var=leven_res)
	
	if verbose:
		print(f"{feature_name} - T-statistic: {t_stat:.2f}, P-value: {p_value:.6f}")

	return p_value

def cohen(df, feature_name, verbose=True):
	group_0 = df[df['Label'] == 0][feature_name].dropna()
	group_1 = df[df['Label'] == 1][feature_name].dropna()

	mean1 = group_0.mean()
	std1 = group_0.std()

	mean2 = group_1.mean()
	std2 = group_1.std()

	cohen = (mean1 - mean2) / np.sqrt((std1**2 + std2**2) / 2)

	if verbose:
		print(f"{feature_name} - cohen: {cohen:.6f}")

	return cohen

def feature_importance_judge(df, feature_name):
	levene_p_val = levene(df, feature_name, False)
	t_p_val = t_test(df, feature_name, levene_p_val>=0.5, False)
	cohen_val = cohen(df, feature_name, False)

# --- 1. Levene 검정 및 T-검정 방식 판단 ---
	alpha = 0.05
	if levene_p_val < alpha:
		t_test_type = "Welch's T-test"
		levene_conclusion = f"p-값 {levene_p_val:.3f}로 등분산성 위배 (p < 0.05)."
	else:
		t_test_type = "표준 T-test"
		levene_conclusion = f"p-값 {levene_p_val:.3f}로 등분산성 만족 (p >= 0.05)."

	print(f"--- 📊 특징 중요도 분석: {feature_name} ---")
	print(f"1. Levene 검정 결과: {levene_conclusion}")
	print(f"   ➡️ {t_test_type}를 사용하여 그룹 평균 차이를 검정합니다.")

	# --- 2. T-검정 및 Cohen's d 해석 ---

	# T-검정 유의성 판단
	is_significant = t_p_val < alpha
	t_conclusion = "유의미함 (p < 0.05)" if is_significant else "유의미하지 않음 (p >= 0.05)"

	# Cohen's d 효과 크기 판단
	cohen_threshold = 0.5
	is_large_effect = abs(cohen_val) >= cohen_threshold
	effect_size = "큼 (≥ 0.5)" if is_large_effect else "작음 (< 0.5)"

	print(f"2. {t_test_type} 결과: p-값 {t_p_val:.3f} ({t_conclusion})")
	print(f"3. Cohen's d 결과: {cohen_val:.3f} (효과 크기: {effect_size})")

	print("\n--- 📝 최종 판단 ---")

	# --- 3. 최종 중요도 판단 (p < 0.05 AND Cohen's d >= 0.5) ---
	if is_significant and is_large_effect:
		print(f"✅ **{feature_name}** 특징은 **중요함**.")
		print(f"   이유: T-검정 결과가 유의미하며 (p={t_p_val:.3f}), 그룹 간 효과 크기(Cohen's d={cohen_val:.3f})가 0.5 이상으로 큼.")
	else:
		print(f"❌ **{feature_name}** 특징은 **중요하지 않음**.")
		
		reasons = []
		if not is_significant:
			reasons.append(f"T-검정 결과가 유의미하지 않아 (p={t_p_val:.3f}) 그룹 간 평균 차이가 통계적으로 입증되지 않음.")
		if not is_large_effect:
			reasons.append(f"T-검정 결과는 유의미할 수 있으나, 그룹 간 효과 크기(Cohen's d={cohen_val:.3f})가 0.5 미만으로 실질적인 차이가 작음.")
		
		print("   이유:")
		for reason in reasons:
			print(f"   - {reason}")





def plot_feature_distribution_violin(df: pd.DataFrame, feature_col: str, label_col: str = 'Label'):
	"""
	주어진 특징에 대해 레이블(0과 1) 별로 바이올린 플롯과 KDE 플롯을 그리는 함수

	Args:
		df (pd.DataFrame): 분석할 데이터프레임.
		feature_col (str): 시각화할 특징 열 이름.
		label_col (str): 레이블 열 이름 (기본값: 'Label').
	"""

	# 1. Figure 및 Axes 설정 (1행 2열)
	fig, axes = plt.subplots(1, 2, figsize=(14, 5))
	fig.suptitle(f'Analysis of {feature_col} by {label_col}', fontsize=16)

	# --- 1. 바이올린 플롯 (Violin Plot) ---
	sns.violinplot(
		x=label_col,
		y=feature_col,
		data=df,
		ax=axes[0],
		palette=['salmon', 'skyblue'], # 레이블 순서에 따라 색상 조정
		inner='quartile', # 내부 중앙값 및 사분위수 표시
		cut=0             # 데이터 범위 밖으로 '바이올린'이 나가지 않도록 설정
	)
	axes[0].set_title('Violin Plot (분포 밀도 및 사분위 비교)')
	axes[0].set_xlabel(label_col)
	axes[0].set_ylabel(feature_col)

	# --- 2. KDE 플롯 (KDE Plot) ---
	sns.kdeplot(
		data=df,
		x=feature_col,
		hue=label_col,
		fill=True,
		alpha=.5,
		linewidth=2,
		ax=axes[1],
		palette=['salmon', 'skyblue'] # 레이블 순서에 따라 색상 조정
	)
	axes[1].set_title('KDE Plot (분포 모양 비교)')
	axes[1].set_xlabel(feature_col)
	axes[1].set_ylabel('Density')

	# 범례 위치 조정
	axes[1].legend(title=label_col, labels=['0', '1'], loc='upper right')

	plt.tight_layout(rect=[0, 0, 1, 0.95])
	plt.show()