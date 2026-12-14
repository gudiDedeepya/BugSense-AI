#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    cin >> n;

    vector<int> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    vector<int> sorted_a = a;
    sort(sorted_a.begin(), sorted_a.end());

    long long smallest_product = (long long)sorted_a[0] * sorted_a[1];
    long long largest_product =
        (long long)sorted_a[n - 1] * sorted_a[n - 2];
    long long answer = max(smallest_product, largest_product);

    cout << answer << '\n';
    return 0;
}
