# points_thr = 5
# cluster_thr = 4 
# cluster_by_center_thr = 4
# root_thr = 1
# kpt_thr = 0.3
# gaussian_hyper= dict(
#         radius=2,
#         root_radius=4,
#     )
# group_fast = True


points_thr = 5
cluster_thr = 2               # Abbassato (separa i centri vicini)
cluster_by_center_thr = 2     # Abbassato (evita di rubare punti da altre linee)
root_thr = 1
kpt_thr = 0.45                 # Alzato (rimuove il rumore tra le linee)
gaussian_hyper= dict(
        radius=2,
        root_radius=4,
    )
group_fast = True