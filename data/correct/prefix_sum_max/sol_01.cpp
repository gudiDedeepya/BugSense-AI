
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
    long long sum = 0;

    for (int i = 0; i < n; i++) {
        sum += a[i];
        if (sum > best) {
            best = sum;
        }
    }

    cout << best << '\n';

    return 0;
}
