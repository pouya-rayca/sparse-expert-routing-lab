# Held-out routing study

Each row averages independent gate replicas. Intervals describe paired differences in cross-rack KiB relative to striped placement at zero price for the same policy and source regime.

| Regime | Placement | Price | Policy | Mass | Recall | Cross-rack KiB | Paired change (95%) | Peak outbound KiB | Oracle gap |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| matched | coalesced | 0 | optimize | 0.908 | 0.844 | 226.0 | [-172.0, -90.0] | 126.0 | 0.0000 |
| matched | coalesced | 0 | reserve | 0.760 | 0.724 | 248.0 | [-154.0, -74.0] | 130.0 | 0.1473 |
| matched | coalesced | 0.02 | optimize | 0.902 | 0.833 | 134.0 | [-262.0, -170.0] | 103.0 | 0.0000 |
| matched | coalesced | 0.02 | reserve | 0.750 | 0.714 | 156.0 | [-246.0, -166.0] | 104.0 | 0.1557 |
| matched | coalesced | 0.08 | optimize | 0.882 | 0.854 | 100.0 | [-304.0, -198.0] | 89.0 | 0.0000 |
| matched | coalesced | 0.08 | reserve | 0.761 | 0.755 | 92.0 | [-316.0, -226.0] | 82.0 | 0.1164 |
| matched | linear | 0 | optimize | 0.908 | 0.844 | 230.0 | [-168.0, -86.0] | 114.0 | 0.0000 |
| matched | linear | 0 | reserve | 0.760 | 0.724 | 254.0 | [-146.0, -70.0] | 126.0 | 0.1473 |
| matched | linear | 0.02 | optimize | 0.902 | 0.844 | 136.0 | [-260.0, -168.0] | 96.0 | 0.0000 |
| matched | linear | 0.02 | reserve | 0.746 | 0.719 | 158.0 | [-244.0, -164.0] | 96.0 | 0.1591 |
| matched | linear | 0.08 | optimize | 0.879 | 0.859 | 100.0 | [-304.0, -200.0] | 80.0 | 0.0000 |
| matched | linear | 0.08 | reserve | 0.760 | 0.760 | 102.0 | [-306.0, -218.0] | 76.0 | 0.1228 |
| matched | striped | 0 | optimize | 0.908 | 0.844 | 350.0 | [0.0, 0.0] | 171.0 | 0.0000 |
| matched | striped | 0 | reserve | 0.760 | 0.724 | 360.0 | [0.0, 0.0] | 167.0 | 0.1473 |
| matched | striped | 0.02 | optimize | 0.902 | 0.839 | 244.0 | [-140.0, -74.0] | 141.0 | 0.0000 |
| matched | striped | 0.02 | reserve | 0.763 | 0.724 | 260.0 | [-138.0, -62.0] | 141.0 | 0.1413 |
| matched | striped | 0.08 | optimize | 0.874 | 0.802 | 188.0 | [-192.0, -132.0] | 123.0 | 0.0000 |
| matched | striped | 0.08 | reserve | 0.736 | 0.688 | 192.0 | [-196.0, -136.0] | 115.0 | 0.1373 |
| shifted | coalesced | 0 | optimize | 0.908 | 0.844 | 478.0 | [64.0, 146.0] | 176.0 | 0.0000 |
| shifted | coalesced | 0 | reserve | 0.760 | 0.724 | 472.0 | [66.0, 156.0] | 181.0 | 0.1473 |
| shifted | coalesced | 0.02 | optimize | 0.900 | 0.823 | 390.0 | [-20.0, 56.0] | 139.0 | 0.0000 |
| shifted | coalesced | 0.02 | reserve | 0.749 | 0.693 | 372.0 | [-32.0, 52.0] | 141.0 | 0.1483 |
| shifted | coalesced | 0.08 | optimize | 0.875 | 0.776 | 334.0 | [-96.0, 12.0] | 125.0 | 0.0000 |
| shifted | coalesced | 0.08 | reserve | 0.712 | 0.620 | 296.0 | [-112.0, -18.0] | 115.0 | 0.1338 |
| shifted | linear | 0 | optimize | 0.908 | 0.844 | 468.0 | [54.0, 138.0] | 177.0 | 0.0000 |
| shifted | linear | 0 | reserve | 0.760 | 0.724 | 472.0 | [66.0, 158.0] | 186.0 | 0.1473 |
| shifted | linear | 0.02 | optimize | 0.902 | 0.828 | 392.0 | [-26.0, 64.0] | 144.0 | 0.0000 |
| shifted | linear | 0.02 | reserve | 0.757 | 0.703 | 374.0 | [-34.0, 58.0] | 146.0 | 0.1417 |
| shifted | linear | 0.08 | optimize | 0.875 | 0.771 | 334.0 | [-96.0, 14.0] | 125.0 | 0.0000 |
| shifted | linear | 0.08 | reserve | 0.709 | 0.615 | 296.0 | [-110.0, -20.0] | 117.0 | 0.1364 |
| shifted | striped | 0 | optimize | 0.908 | 0.844 | 376.0 | [0.0, 0.0] | 164.0 | 0.0000 |
| shifted | striped | 0 | reserve | 0.760 | 0.724 | 362.0 | [0.0, 0.0] | 159.0 | 0.1473 |
| shifted | striped | 0.02 | optimize | 0.902 | 0.833 | 288.0 | [-110.0, -66.0] | 138.0 | 0.0000 |
| shifted | striped | 0.02 | reserve | 0.737 | 0.703 | 272.0 | [-114.0, -66.0] | 129.0 | 0.1614 |
| shifted | striped | 0.08 | optimize | 0.873 | 0.807 | 222.0 | [-176.0, -130.0] | 114.0 | 0.0000 |
| shifted | striped | 0.08 | reserve | 0.720 | 0.688 | 208.0 | [-196.0, -122.0] | 109.0 | 0.1392 |
