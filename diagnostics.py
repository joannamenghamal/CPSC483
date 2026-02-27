from probability4e import BayesNet, enumeration_ask

# Build the Bayesian Network from the Asia/lung disease diagram
T, F = True, False

# BayesNet nodes: (variable, parents, CPT)
# CPT for nodes with parents is a dict mapping parent truth values to P(node=True)
asia_net = BayesNet([
    ('Asia',       '',            0.01),
    ('Smoking',    '',            0.5),
    ('TB',         'Asia',        {T: 0.05, F: 0.01}),
    ('Cancer',     'Smoking',     {T: 0.1,  F: 0.01}),
    ('Bronchitis', 'Smoking',     {T: 0.6,  F: 0.3}),
    ('TBorC',      'TB Cancer',   {(T,T): 1.0, (T,F): 1.0, (F,T): 1.0, (F,F): 0.0}),
    ('Xray',       'TBorC',       {T: 0.99, F: 0.05}),
    ('Dyspnea',    'TBorC Bronchitis',
                                  {(T,T): 0.9, (T,F): 0.7, (F,T): 0.8, (F,F): 0.1}),
])


class Diagnostics:
    def __init__(self):
        self.net = asia_net

    def diagnose(self, visit_to_asia, smoking, xray_result, dyspnea):
        # Build evidence dict, only including non-NA observations
        evidence = {}

        if visit_to_asia == 'Yes':
            evidence['Asia'] = True
        elif visit_to_asia == 'No':
            evidence['Asia'] = False

        if smoking == 'Yes':
            evidence['Smoking'] = True
        elif smoking == 'No':
            evidence['Smoking'] = False

        if xray_result == 'Abnormal':
            evidence['Xray'] = True
        elif xray_result == 'Normal':
            evidence['Xray'] = False

        if dyspnea == 'Present':
            evidence['Dyspnea'] = True
        elif dyspnea == 'Absent':
            evidence['Dyspnea'] = False

        # Query each disease
        tb_dist       = enumeration_ask('TB',         evidence, self.net)
        cancer_dist   = enumeration_ask('Cancer',     evidence, self.net)
        bronchitis_dist = enumeration_ask('Bronchitis', evidence, self.net)

        p_tb         = tb_dist[True]
        p_cancer     = cancer_dist[True]
        p_bronchitis = bronchitis_dist[True]

        results = {
            'TB':         p_tb,
            'Cancer':     p_cancer,
            'Bronchitis': p_bronchitis,
        }

        best_disease = max(results, key=results.get)
        best_prob    = results[best_disease]

        return [best_disease, best_prob]
