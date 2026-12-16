"""Run the whole P2 pipeline in order: python -m src.p2_tabular_hybrid.run_all"""
from src.p2_tabular_hybrid import tabular, hybrid, shap_analysis


if __name__ == "__main__":
    tabular.main()        # tabular benchmark + best_tabular_probs.npy
    hybrid.main()         # GNN-embedding hybrid (needs P3 embeddings)
    shap_analysis.main()  # SHAP + false-negative analysis
