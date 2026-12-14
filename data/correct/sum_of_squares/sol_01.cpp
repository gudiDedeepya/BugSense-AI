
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
        total += (long long)a[i] * a[i];
    }

    cout << total << '\n';

    return 0;
}
