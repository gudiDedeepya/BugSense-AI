#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    cin >> n;

    vector<int> a(n);

    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    long long best = LLONG_MIN;

    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            long long p = (long long)a[i] * a[j];

            if (p > best) {
                best = p;
            }
        }
    }

    cout << best << '\n';

    return 0;
}