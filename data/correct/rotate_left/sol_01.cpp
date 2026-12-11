#include <bits/stdc++.h>
using namespace std;

int main() {
    int n, k;
    cin >> n >> k;

    vector<int> arr(n);

    for (int i = 0; i < n; i++) {
        cin >> arr[i];
    }

    k = k % n;

    for (int i = k; i < n; i++) {
        cout << arr[i] << " ";
    }

    for (int i = 0; i < k; i++) {
        cout << arr[i];

        if (i != k - 1) {
            cout << " ";
        }
    }

    cout << '\n';

    return 0;
}