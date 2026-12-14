#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    cin >> n;

    vector<int> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    long long total = 0;
    for (int i = 0; i < n; i++) {
        long long value = a[i];
        long long magnitude = value < 0 ? -value : value;
        for (long long count = 0; count < magnitude; count++) {
            total += magnitude;
        }
    }

    cout << total << '\n';
    return 0;
}
