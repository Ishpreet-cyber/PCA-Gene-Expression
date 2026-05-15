"""
PCA Analysis on Gene Expression Data (GSE5325)

Assignment: Reproduce Figure 1 from Nature primer on Breast Cancer classification
Goal:
1. Extract XBP1 and GATA3 expression levels and create scatter plot (Figure 1a)
2. Run PCA and project 2D points onto PC1 (Figure 1c)

Data files:
- class.tsv: Labels (1=ER+, 0=ER-)
- filtered_tsv.gz: Gene expression matrix (genes as columns)
- columns_tsv.gz: Gene ID to name mapping
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import gzip
import os

def load_data(data_dir='.'):
    """Load the three data files."""
    print("Step 1: Loading data files...")
    
    classes = pd.read_csv(os.path.join(data_dir, 'class.tsv'), sep='\t', header=None)
    classes = classes.iloc[:, 0]
    print(f"  Loaded class labels: {len(classes)} samples")
    print(f"  Class distribution: ER- (0): {(classes==0).sum()}, ER+ (1): {(classes==1).sum()}")
    

    expression_matrix = pd.read_csv(
        os.path.join(data_dir, 'filtered.tsv.gz'),
        sep='\t',
        compression='gzip'
    )
    expression_matrix.columns = expression_matrix.columns.str.strip()
    print(f"  Loaded expression matrix: {expression_matrix.shape[0]} samples × {expression_matrix.shape[1]} genes")
    

    gene_mapping = pd.read_csv(
        os.path.join(data_dir, 'columns.tsv.gz'),
        sep='\t',
        compression='gzip',
        comment='#',
        usecols=['ID', 'GeneSymbol']
    )
    gene_mapping.columns = ['gene_id', 'gene_name']
    gene_mapping['gene_id'] = gene_mapping['gene_id'].astype(str).str.strip()
    gene_mapping['gene_name'] = gene_mapping['gene_name'].astype(str).str.strip()
    print(f"  Loaded gene mapping: {len(gene_mapping)} genes")
    
    return classes, expression_matrix, gene_mapping


def find_gene_ids(gene_mapping, gene_names):
    """Find the numeric gene IDs for specified gene names."""
    print("\nStep 2: Finding gene IDs...")
    gene_ids = {}
    
    for gene_name in gene_names:
        matches = gene_mapping[gene_mapping['gene_name'].str.upper() == gene_name.upper()]
        
        if len(matches) > 0:
            gene_id = matches.iloc[0]['gene_id']
            gene_ids[gene_name] = str(gene_id)
            print(f"  Found {gene_name}: ID = {gene_id}")
        else:
            print(f"  WARNING: {gene_name} not found in gene mapping!")
    
    return gene_ids


def extract_gene_expression(expression_matrix, gene_ids):
    """Extract expression levels for specified genes."""
    print("\nStep 3: Extracting expression levels...")
    selected_data = {}
    for gene_name, gene_id in gene_ids.items():
        gene_id_str = str(gene_id).strip()
        if gene_id_str in expression_matrix.columns:
            selected_data[gene_name] = expression_matrix[gene_id_str]
            print(f"  Extracted {gene_name} expression (n={len(selected_data[gene_name])} samples)")
        else:
            print(f"  WARNING: Gene ID {gene_id} not found in expression matrix columns!")
    
    return pd.DataFrame(selected_data)


def plot_scatter(gene_expression, classes, output_file='figure_1a_scatter.png'):
    """Create scatter plot of XBP1 vs GATA3 expression, colored by class."""
    print("\nStep 4: Creating scatter plot (Figure 1a)...")
    fig, ax = plt.subplots(figsize=(10, 8))
    er_negative = gene_expression[classes == 0]
    er_positive = gene_expression[classes == 1]
    ax.scatter(er_negative['GATA3'], er_negative['XBP1'], 
              c='blue', label='ER- (0)', alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
    ax.scatter(er_positive['GATA3'], er_positive['XBP1'], 
              c='red', label='ER+ (1)', alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel('GATA3 Expression', fontsize=12, fontweight='bold')
    ax.set_ylabel('XBP1 Expression', fontsize=12, fontweight='bold')
    ax.set_title('Figure 1a: Gene Expression (XBP1 vs GATA3) by ER Status', 
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"  Saved scatter plot to {output_file}")
    plt.close()


def run_pca(expression_matrix, n_components=2):
    """Run PCA on the gene expression matrix."""
    print("\nStep 5: Running PCA on full gene expression matrix...")
    scaler = StandardScaler()
    expression_scaled = scaler.fit_transform(expression_matrix)
    print(f"  Standardized data shape: {expression_scaled.shape}")
    pca = PCA(n_components=n_components)
    pca_transformed = pca.fit_transform(expression_scaled)
    print(f"\n  Explained variance ratio:")
    for i, var in enumerate(pca.explained_variance_ratio_):
        print(f"    PC{i+1}: {var*100:.2f}%")
    print(f"    Total: {sum(pca.explained_variance_ratio_)*100:.2f}%")
    
    return pca, pca_transformed


def project_genes_to_pc1(gene_expression, pca_model, classes, output_file='figure_1c_projection.png'):
    """Project XBP1 vs GATA3 2D points onto PC1."""
    print("\nStep 6: Projecting 2D gene expression onto PC1...")
    scaler = StandardScaler()
    genes_scaled = scaler.fit_transform(gene_expression)
    pca_2d = PCA(n_components=1)
    pc1_projection = pca_2d.fit_transform(genes_scaled)
    print(f"  PC1 explained variance: {pca_2d.explained_variance_ratio_[0]*100:.2f}%")
    print(f"  Projection shape: {pc1_projection.shape}")
    fig, ax = plt.subplots(figsize=(12, 6))
    er_negative_mask = classes == 0
    er_positive_mask = classes == 1
    jitter_strength = 0.03
    ax.scatter(pc1_projection[er_negative_mask, 0], 
              np.random.normal(2, jitter_strength, er_negative_mask.sum()),
              c='black', alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
    ax.scatter(pc1_projection[er_positive_mask, 0], 
              np.random.normal(2, jitter_strength, er_positive_mask.sum()),
              c='red', alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
    ax.scatter(pc1_projection[er_negative_mask, 0], 
              np.random.normal(1, jitter_strength, er_negative_mask.sum()),
              c='black', alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
    ax.scatter(pc1_projection[er_positive_mask, 0],
              np.random.normal(0, jitter_strength, er_positive_mask.sum()),
              c='red', alpha=0.6, s=80, edgecolors='black', linewidth=0.5)
    
    ax.set_xlabel('Projection onto PC1', fontsize=12, fontweight='bold')
    ax.set_ylabel('', fontsize=12, fontweight='bold')
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['ER+', 'ER-', 'All'])
    ax.set_title('Figure 1C', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"  Saved projection plot to {output_file}")
    plt.close()
    
    return pc1_projection


def main():
    """Execute the entire analysis pipeline."""
    print("="*70)
    print("PCA Analysis on Breast Cancer Gene Expression Data (GSE5325)")
    print("="*70)
    data_dir = '.'
    classes, expression_matrix, gene_mapping = load_data(data_dir)
    gene_ids = find_gene_ids(gene_mapping, ['XBP1', 'GATA3'])
    if len(gene_ids) < 2:
        print("\nERROR: Could not find both XBP1 and GATA3!")
        return
    gene_expression = extract_gene_expression(expression_matrix, gene_ids)
    if gene_expression.isnull().any().any():
        print("\nWARNING: Expression data contains NaN values!")
        gene_expression = gene_expression.dropna()
        print(f"  Removed NaN rows. Remaining samples: {len(gene_expression)}")
    plot_scatter(gene_expression, classes)
    pca_model, pca_transformed = run_pca(expression_matrix)
    projection = project_genes_to_pc1(gene_expression, pca_model, classes)
    
    print("\n" + "="*70)
    print("ANALYSIS COMPLETE!")
    print("="*70)
    print("\nGenerated files:")
    print("  - figure_1a_scatter.png: Scatter plot of XBP1 vs GATA3")
    print("  - figure_1c_projection.png: PC1 projection of XBP1 & GATA3")


if __name__ == '__main__':
    main()
