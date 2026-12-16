#include <bits/stdc++.h>
using namespace std;
int main() {
  int n;
  cin >> n;
  long long answer = 0, value;
  for (int i = 0; i < n; ++i) {
    cin >> value;
    answer += value;
  }
  cout << answer << '\n';
}
