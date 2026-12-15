#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    long long k;
    cin >> n >> k;

    vector<long long> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    long long ordered_count = 0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i != j) {
                long long sum = (long long)a[i] + a[j];
                if (sum >= k) {
                    ordered_count++;
                }
            }
        }
    }

    long long answer = ordered_count / 2;
    cout << answer << '\n';
    return 0;
}
