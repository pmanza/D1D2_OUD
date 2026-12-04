#!/usr/bin/env python3
"""Code to perform the regularized CCA analysis, as in the manuscript "Striatal dopamine receptor binding imbalance in opioid use disorder".

Required input tables
---------------------
brain_features_csv
    One row per participant; an ID column plus numeric imaging features.
behavior_features_csv
    One row per participant; the same ID column plus numeric clinical factor
    scores. Factor estimation is an upstream analysis and is not performed here.
covariates_csv
    One row per participant; the same ID column plus age and/or other nuisance
    covariates. Covariates may be numeric or categorical.

See config.example.json and README.md for all analysis settings.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from regularized_cca import *

def load_table(path,idcol):
    d=pd.read_csv(path)
    if idcol not in d: raise ValueError(f"{path}: missing ID column {idcol!r}")
    if d[idcol].duplicated().any(): raise ValueError(f"{path}: duplicate subject IDs")
    return d

def resolve(base,p): return (base/p).resolve() if not Path(p).is_absolute() else Path(p)

def main():
    # STEP 1: Read the configuration. Input/output paths are resolved relative
    # to this file unless an absolute path is supplied.
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument("config",type=Path); a=ap.parse_args()
    cfg=json.loads(a.config.read_text()); base=a.config.resolve().parent; idc=cfg["subject_id_column"]
    
    # STEP 2: Read the three subject-level tables and enforce unique IDs.
    b=load_table(resolve(base,cfg["brain_features_csv"]),idc)
    h=load_table(resolve(base,cfg["behavior_features_csv"]),idc)
    c=load_table(resolve(base,cfg["covariates_csv"]),idc)
    
    # STEP 3: Select analysis columns. A null feature list means "all columns
    # except subject ID"; explicit lists are safer when files contain metadata.
    bcols=cfg.get("brain_feature_columns") or [z for z in b if z!=idc]
    hcols=cfg.get("behavior_feature_columns") or [z for z in h if z!=idc]
    ccols=cfg["covariate_columns"]
    
    # STEP 4: Inner-join participants by ID and apply prespecified exclusions.
    d=b[[idc]+bcols].merge(h[[idc]+hcols],on=idc,how="inner").merge(c[[idc]+ccols],on=idc,how="inner")
    d=d[~d[idc].astype(str).isin({str(z) for z in cfg.get("exclude_subject_ids",[])})].copy()
    n_before_outlier_screening=len(d)
    if d[bcols+hcols].isna().any().any(): raise ValueError("Brain/behavior features contain missing values; impute upstream or use complete cases explicitly.")
    
    # STEP 5: Form brain (X), behavior (Y), and encoded covariate matrices.
    # Missing brain/behavior observations must be addressed upstream rather
    # than silently imputed here.
    x=d[bcols].to_numpy(float); y=d[hcols].to_numpy(float); cov=covariate_matrix(d,ccols)
    
    # STEP 6: Apply covariate adjustment and transformations. We
    # residualized age from brain but not behavioral features
    if cfg.get("residualize_brain",True): x=residualize(x,cov)
    if cfg.get("residualize_behavior",False): y=residualize(y,cov)
    if cfg.get("rank_gaussianize_behavior",True): y=rank_gaussianize(y)
    x=StandardScaler().fit_transform(x); y=StandardScaler().fit_transform(y)
    
    # STEP 7: OPTIONAL: Screen and remove multivariate outliers using robust z scores for PC1 in
    # each data block. You can set the threshold (e.g., robust |z| > 3.5) in the json file.
    removed=pd.DataFrame(columns=[idc,"brain_pc1_robust_z","behavior_pc1_robust_z"])
    od=cfg["pca_outlier_detection"]
    if od.get("enabled",True):
        bx=PCA(1).fit_transform(x)[:,0]; by=PCA(1).fit_transform(y)[:,0]
        zx,zy=robust_z(bx),robust_z(by); bad=(abs(zx)>od["robust_z_threshold"])|(abs(zy)>od["robust_z_threshold"])
        removed=pd.DataFrame({idc:d.loc[bad,idc].values,"brain_pc1_robust_z":zx[bad],"behavior_pc1_robust_z":zy[bad]})
        d=d.loc[~bad].reset_index(drop=True); x=x[~bad]; y=y[~bad]
    
    # STEP 8: Construct the matrices for CCA. In the manuscript, two brain PCs
    # and the five original clinical factor scores were used.
    xs,xp=prepare_pca(x,cfg["brain_pca"]); ys,yp=prepare_pca(y,cfg["behavior_pca"])
    rng=np.random.default_rng(cfg["random_seed"])
    
    # STEP 9: Select the two ridge penalties by mean held-out LV1 correlation
    # over repeated random train/test splits.
    cv=repeated_cv(xs,ys,cfg["ridge_alpha_x"],cfg["ridge_alpha_y"],cfg["cross_validation"]["repeats"],cfg["cross_validation"]["test_fraction"],rng)
    ax,ay=float(cv.iloc[0].alpha_x),float(cv.iloc[0].alpha_y); fit=fit_ridge_cca(xs,ys,ax,ay)
    u=xs@fit.wx[:,0]; v=ys@fit.wy[:,0]; observed=float(np.corrcoef(u,v)[0,1])
    
    # STEP 10: Test LV1 by permuting participant rows of the behavior matrix.
    null=np.empty(cfg["permutations"])
    for i in range(len(null)): null[i]=fit_ridge_cca(xs,ys[rng.permutation(len(ys))],ax,ay).correlations[0]
    p=(1+np.sum(null>=observed))/(len(null)+1)
    
    # STEP 11: Save the scores, loadings, null distribution, and summary. 
    # Structure coefficients use the same-set variate;
    # cross-loadings use the opposite-set variate.
    out=resolve(base,cfg["output_directory"]); out.mkdir(parents=True,exist_ok=True)
    (out/"config_used.json").write_text(json.dumps(cfg,indent=2)+"\n")
    cv.to_csv(out/"cv_grid_summary.csv",index=False); removed.to_csv(out/"removed_outliers.csv",index=False)
    pd.DataFrame({idc:d[idc],"brain_variate_LV1":u,"behavior_variate_LV1":v}).to_csv(out/"canonical_scores.csv",index=False)
    pd.DataFrame({"permuted_LV1_r":null}).to_csv(out/"permutation_null.csv",index=False)
    pd.DataFrame({"feature":bcols,"structure_coefficient":corr_columns(x,u),"cross_loading":corr_columns(x,v)}).to_csv(out/"brain_loadings.csv",index=False)
    pd.DataFrame({"feature":hcols,"structure_coefficient":corr_columns(y,v),"cross_loading":corr_columns(y,u)}).to_csv(out/"behavior_loadings.csv",index=False)
   
    # STEP 12: Optionally refit CCA after omitting each participant (Jackknife stability)
    if cfg.get("run_jackknife",True):
        jk=[]
        for i in range(len(xs)):
            keep=np.arange(len(xs))!=i; f=fit_ridge_cca(xs[keep],ys[keep],ax,ay)
            jk.append({"left_out_subject":d.loc[i,idc],"LV1_r":f.correlations[0]})
        pd.DataFrame(jk).to_csv(out/"jackknife_LV1.csv",index=False)
    summary={"n_before_outlier_screening":n_before_outlier_screening,"n_analyzed":len(d),"n_outliers_removed":len(removed),"selected_alpha_x":ax,"selected_alpha_y":ay,"LV1_r":observed,"permutation_p_one_sided":p,"permutations":len(null),"brain_pca_explained_variance":None if xp is None else xp.explained_variance_ratio_.tolist(),"behavior_pca_explained_variance":None if yp is None else yp.explained_variance_ratio_.tolist()}
    (out/"analysis_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    plt.figure(figsize=(5,4)); plt.hist(null,bins=35,color="#777777",edgecolor="white"); plt.axvline(observed,color="#b2182b",lw=2); plt.xlabel("Permuted LV1 canonical correlation"); plt.ylabel("Count"); plt.tight_layout(); plt.savefig(out/"permutation_histogram.png",dpi=300); plt.close()
    print(json.dumps(summary,indent=2)); print(f"Outputs: {out}")

if __name__ == "__main__": main()
