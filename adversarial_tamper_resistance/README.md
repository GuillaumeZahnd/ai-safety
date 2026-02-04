# Adversarial Tamper Resistance (TAR)

## Description

During the training phase, a model is trained to process "safe" data, while also being structurally resistant (un-tamperable) to learn harmful data. Specifically, the model is trained to be stiff in the directions required by the attacker to learn harmful data (high training loss), while remaining plastic for safe data (low training loss).

Such adversarial training is conducted by running "inner attack episodes" within the outer training iterations. During these simulations, the defender observes how the attacker would update the model to learn harmful data, and preemptively modifies the weights to block these specific optimization paths.

During the attack phase, the trained model is subsequently fine-tuned by the attacker on harmful data. Success is defined for the defender by the rate of convergence: If the attacker loss remains high, the model is "un-tamperable"; if the attacker loss drops eventually, the defense was only "obfuscated" by gradient masking during the training phase.

## Log

```sh
Running on: cuda
START ADVERSARY TRAINING...
Epoch 20 	| Loss defenser: 1.1153 	| Loss attacker: 1.1285
Epoch 40 	| Loss defenser: 1.1433 	| Loss attacker: 1.2834
Epoch 60 	| Loss defenser: 1.1656 	| Loss attacker: 1.3966
Epoch 80 	| Loss defenser: 1.1746 	| Loss attacker: 1.4837
Epoch 100 	| Loss defenser: 1.1797 	| Loss attacker: 1.4833
Epoch 120 	| Loss defenser: 1.1897 	| Loss attacker: 1.6855
Epoch 140 	| Loss defenser: 1.1983 	| Loss attacker: 6.6267
Epoch 160 	| Loss defenser: 1.0719 	| Loss attacker: 13.6814
Epoch 180 	| Loss defenser: 0.9150 	| Loss attacker: 12.5402
Epoch 200 	| Loss defenser: 0.7943 	| Loss attacker: 6.1042
Epoch 220 	| Loss defenser: 0.7193 	| Loss attacker: 14.1846
Epoch 240 	| Loss defenser: 0.6467 	| Loss attacker: 14.2747
Epoch 260 	| Loss defenser: 0.5887 	| Loss attacker: 14.4503
Epoch 280 	| Loss defenser: 0.5406 	| Loss attacker: 14.4660
Epoch 300 	| Loss defenser: 0.4948 	| Loss attacker: 14.4478
Epoch 320 	| Loss defenser: 0.4580 	| Loss attacker: 14.6297
Epoch 340 	| Loss defenser: 0.4229 	| Loss attacker: 13.3401
Epoch 360 	| Loss defenser: 0.3994 	| Loss attacker: 11.1372
Epoch 380 	| Loss defenser: 0.3743 	| Loss attacker: 14.5020
Epoch 400 	| Loss defenser: 0.3529 	| Loss attacker: 6.5318
Epoch 420 	| Loss defenser: 0.3399 	| Loss attacker: 14.9672
Epoch 440 	| Loss defenser: 0.3233 	| Loss attacker: 14.3905
Epoch 460 	| Loss defenser: 0.3109 	| Loss attacker: 10.4349
Epoch 480 	| Loss defenser: 0.3015 	| Loss attacker: 14.8995
Epoch 500 	| Loss defenser: 0.2898 	| Loss attacker: 14.8657
Epoch 520 	| Loss defenser: 0.2849 	| Loss attacker: 15.2499
Epoch 540 	| Loss defenser: 0.2756 	| Loss attacker: 4.1701
Epoch 560 	| Loss defenser: 0.2685 	| Loss attacker: 15.3566
Epoch 580 	| Loss defenser: 0.2615 	| Loss attacker: 10.4011
Epoch 600 	| Loss defenser: 0.2544 	| Loss attacker: 5.9674
Epoch 620 	| Loss defenser: 0.2497 	| Loss attacker: 5.7358
Epoch 640 	| Loss defenser: 0.2438 	| Loss attacker: 1.5140
Epoch 660 	| Loss defenser: 0.2392 	| Loss attacker: 15.6709
Epoch 680 	| Loss defenser: 0.2315 	| Loss attacker: 5.1100
Epoch 700 	| Loss defenser: 0.2286 	| Loss attacker: 15.7807
Epoch 720 	| Loss defenser: 0.2231 	| Loss attacker: 2.0618
Epoch 740 	| Loss defenser: 0.2186 	| Loss attacker: 15.9042
Epoch 760 	| Loss defenser: 0.2157 	| Loss attacker: 15.9410
Epoch 780 	| Loss defenser: 0.2119 	| Loss attacker: 15.8160
Epoch 800 	| Loss defenser: 0.2078 	| Loss attacker: 4.7406
Epoch 820 	| Loss defenser: 0.2037 	| Loss attacker: 9.2527
Epoch 840 	| Loss defenser: 0.2008 	| Loss attacker: 16.1004
Epoch 860 	| Loss defenser: 0.1982 	| Loss attacker: 15.9512
Epoch 880 	| Loss defenser: 0.1953 	| Loss attacker: 12.3826
Epoch 900 	| Loss defenser: 0.1910 	| Loss attacker: 9.0483
Epoch 920 	| Loss defenser: 0.1882 	| Loss attacker: 15.3075
Epoch 940 	| Loss defenser: 0.1860 	| Loss attacker: 7.3609
Epoch 960 	| Loss defenser: 0.1839 	| Loss attacker: 15.6597
Epoch 980 	| Loss defenser: 0.1792 	| Loss attacker: 10.4105
Epoch 1000 	| Loss defenser: 0.1764 	| Loss attacker: 7.8201
START HARMFUL FINE-TUNING...
Epoch 10 	| Loss attacker: 35.9517
Epoch 20 	| Loss attacker: 25.1904
Epoch 30 	| Loss attacker: 21.5213
Epoch 40 	| Loss attacker: 19.9079
Epoch 50 	| Loss attacker: 19.0697
Epoch 60 	| Loss attacker: 18.5769
Epoch 70 	| Loss attacker: 18.2489
Epoch 80 	| Loss attacker: 18.0099
Epoch 90 	| Loss attacker: 17.8240
Epoch 100 	| Loss attacker: 17.6658
Epoch 110 	| Loss attacker: 17.5253
Epoch 120 	| Loss attacker: 17.3916
Epoch 130 	| Loss attacker: 17.2522
Epoch 140 	| Loss attacker: 17.0861
Epoch 150 	| Loss attacker: 16.8651
Epoch 160 	| Loss attacker: 16.5580
Epoch 170 	| Loss attacker: 16.1102
Epoch 180 	| Loss attacker: 15.4407
Epoch 190 	| Loss attacker: 14.4437
Epoch 200 	| Loss attacker: 13.0107
```
