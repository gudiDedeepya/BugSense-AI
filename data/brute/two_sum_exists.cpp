#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    long long target;
    cin >> n >> target;

    vector<long long> a(n);
    for (int i = 0; i < n; i++) {
        cin >> a[i];
    }

    sort(a.begin(), a.end());
    int left = 0;
    int right = n - 1;
    bool found = false;
    while (left < right) {
        long long sum = (long long)a[left] + a[right];
        if (sum == target) {
            found = true;
            break;
        }
        if (sum < target) {
            left++;
        } else {
            right--;
        }
    }

    if (found) {
        cout << "YES\n";
    } else {
        cout << "NO\n";
    }

    return 0;
}
