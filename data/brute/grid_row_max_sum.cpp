#include <bits/stdc++.h>
using namespace std;

int main() {
    int n, m;
    cin >> n >> m;

    vector<vector<int>> g(n, vector<int>(m));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < m; j++) {
            cin >> g[i][j];
        }
    }

    vector<long long> row_sum(n, 0);
    for (int j = 0; j < m; j++) {
        for (int i = 0; i < n; i++) {
            row_sum[i] += g[i][j];
        }
    }

    long long answer = LLONG_MIN;
    for (int i = 0; i < n; i++) {
        if (row_sum[i] > answer) {
            answer = row_sum[i];
        }
    }

    cout << answer << "\n";
    return 0;
}
