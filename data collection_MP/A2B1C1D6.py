import pandas as pd
from mp_api.client import MPRester
from matminer.featurizers.conversions import StrToComposition, CompositionToOxidComposition

API_KEY = "******"

def main():
    # 1
    with MPRester(API_KEY) as mpr:
        results = mpr.materials.summary.search(
            formula="A2B1C1D6",
            num_elements=4,
            fields=[
                "material_id", "formula_pretty", 'cbm', 'vbm', "efermi", "structure",
                "density", "band_gap", "formation_energy_per_atom", "volume"
            ]
        )

    df = pd.DataFrame([r.dict() for r in results])
    print("：")
    print(df.head())

    # 2.
    formula = df["formula_pretty"]

    det_ind = []
    for ind, ele in enumerate(formula):
        if ele[-1] != '6':
            det_ind.append(ind)
    df = df.drop(index=det_ind).reset_index(drop=True)

    formula = df["formula_pretty"]
    det_ind2 = []
    for ind, ele in enumerate(formula):
        count = 0
        l = ele.index('2')
        for i in range(l + 1):
            if ele[i].isupper():
                count += 1
        if count > 1:
            det_ind2.append(ind)
    df = df.drop(index=det_ind2).reset_index(drop=True)

    # 3.
    stc = StrToComposition(target_col_id='composition_stc')
    stc.set_n_jobs(1)
    df = stc.featurize_dataframe(df, 'formula_pretty', ignore_errors=True)

    cto = CompositionToOxidComposition(target_col_id='oxid_comp')
    cto.set_n_jobs(1)
    df = cto.featurize_dataframe(df, 'composition_stc', ignore_errors=True)

    print("\n：")
    print(df[["formula_pretty", "composition_stc", "oxid_comp"]].head())
 # 4.
    A_site_ele, B1_site_ele, B2_site_ele, X_site_ele = [], [], [], []
    A_site_oxid, B1_site_oxid, B2_site_oxid, X_site_oxid = [], [], [], []

    for comp, ox_comp in zip(df['composition_stc'], df['oxid_comp']):
        elements = list(comp.elements)
        oxi_states = [ox_comp[el] for el in elements]

        A_site_ele.append(str(elements[0]))
        B1_site_ele.append(str(elements[1]))
        B2_site_ele.append(str(elements[2]))
        X_site_ele.append(str(elements[3]))

        A_site_oxid.append(str(int(oxi_states[0])))
        B1_site_oxid.append(str(int(oxi_states[1])))
        B2_site_oxid.append(str(int(oxi_states[2])))
        X_site_oxid.append(str(int(oxi_states[3])))

    df['A_site_ele'] = A_site_ele
    df['B1_site_ele'] = B1_site_ele
    df['B2_site_ele'] = B2_site_ele
    df['X_site_ele'] = X_site_ele

    df['A_site_oxid'] = A_site_oxid
    df['B1_site_oxid'] = B1_site_oxid
    df['B2_site_oxid'] = B2_site_oxid
    df['X_site_oxid'] = X_site_oxid

    print(df[['formula_pretty', 'A_site_ele', 'A_site_oxid', 'B1_site_ele', 'B1_site_oxid', 'B2_site_ele', 'B2_site_oxid', 'X_site_ele', 'X_site_oxid']].head())

    df.to_csv("A2B1C1D6_filtered_data.csv", index=False, encoding='utf-8-sig')
if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    main()

