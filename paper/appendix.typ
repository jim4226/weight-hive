#import "style.typ": *

#titleline[A][Updating the decision policy]

The primary experiment changes task weights only. In a separate condition the same final projection can also learn from the three action outcomes observed after each vote. The task update is still computed by the rule in Section 3.

#sub[Separate the two decisions]

Let $D$ be the three digit readout rows multiplied by the final normalization gains. Stack $d^top$ above $D$ to obtain $R$. Take the last three columns of $R^top (R R^top)^(-1)$ as $B$. The full update to the final matrix is

$ W = W_0 + a u^top + B V, quad d^top B=0, quad D B=I_3. $

The matrix $V$ starts at zero and holds three rows of length $p$. The extra term cannot change the sign of an A/B comparison at fixed $u$ in exact arithmetic. It can change the positive denominator. We use the original scale for the task regression throughout. We recompute the full denominator when voting, including both changes. A frozen specialist therefore needs only $u$ for its classification function.

#sub[A small in-model update]

Let $g(V)$ be the three centered, order-averaged action scores after subtracting the matched control. For one prompt write $h = r+a(u^top z)+B V z$, $s = sqrt(h^top h/n+epsilon)$, and $l=D h/s$, where $n$ is the hidden dimension. For a perturbation $E$ of $V$, the directional derivative of the digit logits is

$ dif l[E] = ( (D B)/s - (l h^top B)/(n s^2) ) E z. $

Apply control subtraction, permutation alignment, centering and averaging to the derivatives to obtain $J$, the three-row Jacobian of $g$ with respect to the entries of $V$. Let $r_a$ be the vector of three audit totals, centered and divided by four. After the decision we add the reshaped vector

$ 0.3 J^top (J J^top + 0.1 bar(q) I_3)^(-1) (r_a - g(V)), quad
 bar(q)=op("tr")(J J^top)/3. $

We skip the update when $bar(q) < 10^(-14)$ and project back to $norm(B V)_F <= 0.01 norm(W_0)_F$. The step size and scaling are fixed design choices. This arm receives a separate norm budget in addition to the task budget.

#sub[Paired readout]

Before each update, we also evaluate the same menu with $V=0$. We record the difference in the number of audit checks that would pass under the two choices before any veto. Each comparison shares a task state, candidate and test. In a separate run the primary model follows its own decisions for all 44 steps. These two comparisons answer different questions about the immediate vote and the eventual learning trajectory.
