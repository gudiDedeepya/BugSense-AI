#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    long long k;
    cin >> n >> k;

    vector<int> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    long long cnt = 0;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {
            long long s = (long long)a[i] + a[j];
            if (s >= k) {
                cnt++;
            }
        }
    }

    cout << cnt << '\n';
    return 0;
}
