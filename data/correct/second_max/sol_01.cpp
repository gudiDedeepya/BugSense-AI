#include <bits/stdc++.h>
using namespace std;

int main() {
    int n;
    cin >> n;

    vector<int> arr(n);

    for (int i = 0; i < n; i++) {
        cin >> arr[i];
    }

    int maxi = INT_MIN;
    int second_maxi = INT_MIN;

    for (int i = 0; i < n; i++) {
        if (arr[i] > maxi) {
            second_maxi = maxi;
            maxi = arr[i];
        }
        else if (arr[i] < maxi && arr[i] > second_maxi) {
            second_maxi = arr[i];
        }
    }

    if (second_maxi == INT_MIN) {
        cout << "NONE" << '\n';
    }
    else {
        cout << second_maxi << '\n';
    }

    return 0;
}