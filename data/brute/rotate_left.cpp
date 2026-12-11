#include <bits/stdc++.h>
using namespace std;

int main() {
    int n, k;
    cin >> n >> k;

    vector<long long> values(n);
    for (int i = 0; i < n; ++i) {
        cin >> values[i];
    }

    for (int step = 0; step < k; ++step) {
        long long first = values[0];
        for (int i = 0; i < n - 1; ++i) {
            values[i] = values[i + 1];
        }
        values[n - 1] = first;
    }

    for (int i = 0; i < n; ++i) {
        if (i > 0) {
            cout << ' ';
        }
        cout << values[i];
    }
    cout << '\n';

    return 0;
}
