#include <bits/stdc++.h>
using namespace std;
long long positives = -1;
int main() {
  int t;
  cin >> t;
  while (t > 0) {
    --t;
    positives = 0;
    int n;
    cin >> n;
    int i = 0, value;
    while (i++ < n) {
      cin >> value;
      if (value > 0) positives++;
    }
    cout << positives << '\n';
  }
}
