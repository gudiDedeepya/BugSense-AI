#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    cin >> n;

    vector<int> arr(n);

    for (int i = 0; i < n; i++) {
        cin >> arr[i];
    }

    int mini = INT_MAX;
    int index = -1;

    for (int i = 0; i < n; i++) {
        if (arr[i] < mini) {
            mini = arr[i];
            index = i + 1;
        }
    }

    cout << index << '\n';

    return 0;
}