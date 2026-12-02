Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 1 items.

=== ITEM id=8263b6f5a8954798 ===
Gold sentences and facts:
Sentence 0: It gave the JackJumpers a game-high 19-point lead and just about put the result to bed after Sydney had lost Jaylin Galloway (shoulder) and Jonah Bolden (fouled out).
  Fact 0.0: It gave the JackJumpers a game-high 19-point lead.
  Fact 0.1: The lead just about put the result to bed.
  Fact 0.2: Sydney had lost Jaylin Galloway (shoulder).
  Fact 0.3: Sydney had lost Jonah Bolden, who fouled out.
  Fact 0.4: The lead came after Sydney had lost Jaylin Galloway and Jonah Bolden.
Sentence 1: 9:20 p.m. — Nathaniel Lowe makes the play to retire Carroll, and that will bring the Rangers back up to bat with a 10-0 lead.
  Fact 1.0: At 9:20 p.m., Nathaniel Lowe makes the play to retire Carroll.
  Fact 1.1: The play by Nathaniel Lowe will bring the Rangers back up to bat.
  Fact 1.2: The Rangers will be back up to bat with a 10-0 lead.

Retrieved items:
<item 1>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Mid-season recruit Dejan Vasiljevic (24 points, five assists) took centre stage for the Sixers after Cheatham went off.

The two-time NBL champion sank his 200th three-pointer in the first half and hit three more in the fourth quarter as the Sixers broke away.

Advertisement

“He’s a tough SOB,” 36ers coach CJ Bruton said.

“When it comes down to it, from the juniors, to the seniors, to the pros, that’s who he is and he carries that. He’s got respect from everyone, not only our
team, but the league.”

Sixers big man Isaac Humphries, who starred in an upset defeat of Perth last game, had been instrumental earlier on.

The centre (17 points, 11 rebounds) used his size advantage to dominate the paint and help Adelaide remain in the game, despite giving up 10 first-half
turnovers as a team.
</item 1>

<item 2>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Despite being without star big Aron Baynes (suspended) and import guard Shannon Scott (hamstring), the Bullets soared to a second straight victory on Sunday and
snapped a quirky streak in the process.

It was their first win after seven straight losses in Sunday fixtures, in a run that dates back to last season.

Far more importantly, the result levelled Brisbane’s current season record at 4-4 after five rounds.

But it didn’t come easily as fourth-quarter specialists Tasmania trimmed a seven-point deficit back to a single point when Majok Deng drove to the rack with 34
seconds remaining.

Advertisement

The two sides traded blows in the dying stages and the JackJumpers almost sent the game to overtime when they pinched Sam McDaniel’s inbounds pass on the final
play.

Jack McVeigh got a hand in to force the turnover and Tasmania found Jordon Crawford, but his decent look at an attempted game-leveller rimmed out.
</item 2>

<item 3>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Williams produced 21 points and six rebounds for South East Melbourne but Brisbane will still be without Baynes for next weekend’s double-header away to Perth
and at home to Tasmania, and he needs to find some answers.

“We’ve got to have solutions right now for two more games without Banger (Baynes) and that’s the thing that’s sitting right in the front of my head, but scoring
73 points isn’t enough to get it done in this league,” Schueller said.

“Then giving them 96 is way too many as well so we have a lot of stuff that we still have to work on.”

JLA return lifts United to win in Wollongong

Advertisement

Melbourne United have celebrated the long-awaited return of Jo Lual-Acuil but it was fellow centre Ariel Hukporti who starred in a 101-91 defeat of the
lllawarra Hawks.
</item 3>

<item 4>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
The JackJumpers opened up on fire, racing to a 17-4 lead inside the opening five minutes including three balls to Crawford and McVeigh, but United soon steadied
and it was the introduction of Lual-Acuil that inspired it.

Melbourne would close the quarter outscoring Tasmania 17 points to four before three-pointers midway through the second stanza from Bowen and Clark put them up
five.

Advertisement

United were still leading 43-42 at halftime, on the back of 11 extra rebounds and 10 second-chance points, before captain Chris Goulding opened his account at
the start of the second half from downtown.

Clark hit his second long ball of the game soon after to push Melbourne’s lead out to nine, his third stretched it to double-figures and Bowen landed two
surprise ones of his own.
</item 4>

<item 5>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Shea Ili (17 points) and Tanner Krebs (14) also reached double figures for Melbourne.

The result extended United’s winning streak to six games, giving them an 8-1 record on top of the ladder.

Import forward Gary Clark (24 points) and Justin Robinson (20) tried to give Illawarra a lift but Tyler Harvey managed just 10 points, three days after his
clutch three-pointer sealed a thrilling win over Cairns.

Advertisement

In a sloppy start, United committed five turnovers in the first period and trailed at quarter-time for the first time this season.

Clark’s eight points on perfect shooting led Illawarra to a 29-24 advantage at that point.

His tally swelled to 16 by the main break and the Hawks’ lead reached double figures soon after United temporarily lost Travers to injury.

But Goulding caught fire to lead United to a 52-51 at the main break.
</item 5>

<item 6>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Christian Walker had a chance to turn two but couldn't hold onto the ball. The Rangers have the bases loaded with one out.

8:59 p.m. — Lowe keeps the line moving and laces a single up the middle. The Rangers have two runners on with one out. This one could get even more out of hand
for Arizona. Kyle Nelson's night is done.

8:58 p.m. — Jung hits a one-out single for his second hit of the night.

8:53 p.m. — Thomas flies out to left to end the inning.

8:51 p.m. — Gurriel hits a two-out single to give the Diamondbacks a pulse. That'll bring up Alek Thomas.

8:49 p.m. — Heaney notches two quick outs to start the bottom of the second.

8:44 p.m. — The inning ends on a nice throw by Emmanuel Rivera, but what an inning it was for Texas with five runs.
</item 6>

<item 7>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
“I had a couple of opportunities where I’m open and I shot the ball,” Crawford said. “Marcus (Lee) and Majok were setting great screens and in order for me to
get those shots, them guys have to get me open.

“They did a hell of a job in doing that and it was a team effort. The ball was hot, the ball was moving and everybody contributed today.”

Advertisement

Sydney only had themselves to blame for the loss as they went 10-of-37 from three-point range.

Jaylen Adams (18 points, 10 rebounds) and Jordan Hunter (16, five) couldn’t lift the Kings over the line.

“Sometimes you just miss shots,” Kings coach Mahmoud Abdelfattah said.

“We’ve been practising these for the last two-and-a-half months, we got some great looks and at the end of the day that’s the difference.
</item 7>

<item 8>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
But we held on.”

NBA and NBL champion Ian Clark top-scored with 19 points, with rookie Kyle Bowen adding a career-best 17 as did Jo Lual-Acuil along with 10 rebounds.

Advertisement

Jack McVeigh led the way for Tasmania with 20 points and seven rebounds, with Jordon Crawford contributing 16 points and four assists, and Milton Doyle 12
points and five assists.

Tasmania coach Scott Roth was philosophical afterwards, having given up 18 offensive rebounds and lost the battle on the glass by 16.

“We got a little uncharacteristic with our shot selection, which was a credit to them,” he said.

“Then they beat us up on the glass. It’s just little things when you get in those kind of games that are going to make the separation points.”
</item 8>

<item 9>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
The JackJumpers, who trailed by seven at three-quarter time, kept alive their record of winning every fourth term this season, but it wasn’t enough.

Brisbane captain Sobey led from the front as defensive specialist Mitch Norton kept Tasmania’s import Crawford (16 points) relatively quiet until the final
period.

Tyrrell Harrison and Josh Bannan (10 points each) were important for the Bullets, while Chris Smith (11) and Isaac White (10) gave solid contributions off the
bench.

The gut-wrenching loss ended a horror round five for the JackJumpers, who lost at home to Melbourne United before going down to the Bullets.

Advertisement

It left them with a 4-4 record after a strong 4-2 start to the season.
</item 9>

<item 10>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Molloy, the Swans’ star off-season recruit, turned on one of the best performances of her career to demolish their injury-hit hosts.

The former Collingwood ace was a class above as she kicked 3.4 from her 28 possessions and played a crucial role in setting up numerous other Sydney goals.
Loading “She [Molloy] was itching to get in there [in the midfield],” Swans coach Scott Gowans said. “We kept her forward deliberately. It was important Chloe
played a good block of time forward so we could have a look at it.” The Blues lost to Greater Western Sydney by two points on Saturday afternoon, denying them
the chance to leapfrog into the top eight, 8.1 (49) to 7.5 (47).

Narrm reclaim top spot Reigning premiers Narrm have reclaimed top spot on the ladder and their position as flag favourites after defeating third-placed North
Melbourne by 23 points at Ikon Park on Saturday night.
</item 10>

<item 11>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
The guys are going in the right direction. “I’m not disappointed, I’m stoked.”

Bullets shoot down weakened Wildcats

Advertisement

The Brisbane Bullets have shrugged off the absence of two important players to outwork the Wildcats at their home RAC Arena in Perth and produce a performance
full of heart for their 84-79 NBL win.

Both teams were 2-4 coming into Friday’s match and on losing slides, but it was the Wildcats who had the pressure building, even with the Bullets being without
key pair, the suspended Aron Baynes and injured Shannon Scott.

Brisbane scored the first seven points before opening up a 20-point lead in the third quarter and going on to win by five after holding out against a furious
late charge from the home team.

The team effort of the Bullets was outstanding as they got another 17 points from captain Nathan Sobey.
</item 11>

<item 12>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Without a hand being laid on him, ex-NBA forward Cheatham pulled up sore changing direction early in the fourth quarter at Auckland’s Spark Arena on Thursday
night.

Cheatham was unable to put weight on his right leg as Breakers staff helped him from the floor.

He played no further part in the match, but there was no immediate update on his condition after full-time.

Advertisement

“It’s too early. We’ll pray for good news,” said Breakers coach Mody Maor.

Any long-term injury would be troublesome for last season’s runners-up, who have begun the campaign with only one win from four games.

Cheatham’s injury proved a turning point. The Breakers had maintained a slim lead for most of the night as Cheatham (17 points, eight rebounds) combined with
guard Will McDowell-White to strong effect.
</item 12>

<item 13>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Stepping up were acting skipper Bul Kuol (24, played all 40 minutes) and big Sam Waardenburg (22) for the Snakes, who shrugged off last Thursday’s
buzzer-beating heartbreak in Illawarra by taking the NBL’s most prized scalp.

Advertisement

It shot them from fifth to third on the ladder, while sending the Kings slumping from second to fourth.

“We kept moving down the bench to bring guys in,” Cairns coach Adam Forde said. “Everyone responded.

“I’m super happy for the group that they could fill some short-term reward with a win at home.”
</item 13>

<item 14>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Chris Smith put up 16 points, Josh Bannan 15 and Tyrell Harrison 12 to go with five rebounds and three blocks in just 14 minutes.

First-year Bullets coach Justin Schueller couldn’t have been prouder of his team.

Advertisement

“It was a big game for us having dropped four, with two marquees out and we knew we had to come in here and play near a perfect game,” he said.

“My initial thought is just pleasure in how the guys stuck to a plan, and found our advantages consistently throughout the night.”

The Wildcats missed 18 of their first 19 three-point attempts before making a couple midway through the last quarter from Keanu Pinder, who finished with 22
points and five rebounds.

He was a lone shining light for a Wildcats team, who have lost four straight. Again, superstar Bryce Cotton struggled to 10 points and five assists on 3-of-19
shooting.
</item 14>

<item 15>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Advertisement

“We can’t not talk about CG’s couple of threes down the stretch,” coach Dean Vickerman told reporters post-game. “They were pretty incredible.”

Jo Lual-Acuil (16 points) and import Ian Clark (18) also came up with big plays in the final period as Melbourne outscored their opponents 33-25 with the game
on the line.

Lual-Acuil shone in his second game back from a long-term wrist injury, and Clark’s wide-open three restored United’s nine-point buffer with 38 seconds left to
play. Such was Goulding’s confidence in his teammate, he turned around to celebrate the game-sealing bucket with the home crowd before Clark had even released
his shot.

Melbourne had five scorers in double figures in an even team performance in the absence of injured guard Matthew Dellavedova, who has missed two games because
of his latest concussion setback.
</item 15>

<item 16>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
11:04 p.m. — Jung quickly grounds into an inning-ending double play. Now the Diamondbacks just need six runs in the bottom of the ninth to extend the game.

11:02 p.m. — Saalfrank hits Carter, a call that is upheld after Torey Lovullo asked for a review.

10:59 p.m. — After Garver strikes out, Andrew Saalfrank is coming in to face Evan Carter.

10:56 p.m. — Seager leads off the ninth with a ground-rule double.

10:54 p.m. — Thomas hits a bouncer that ends the inning.

10:52 p.m. 3-RUN HOME RUN — Snakes alive? Gurriel launches a 3-run home run to give the crowd something to cheer about. The Rangers' lead is cut to six.

Rangers 11, Diamondbacks 2

10:50 p.m.
</item 16>

<item 17>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Mitch Creek (23 points) led the Phoenix’s charge, import guards Gary Browne (19 points, eight assists) and Will Cummings (18 points) did as they pleased, while
Alan Williams (15 points, 13 rebounds) was influential in his first game of the season following a knee injury.

“We were trading baskets until that second five minutes of the second quarter when the guys got multiple stops in a row and kept scoring freely,” Phoenix coach
Mike Kelly said.

“That was the difference right there, that five-minute patch.”

Advertisement

Import Trey Kell (21 points) top-scored for Adelaide, while Dejan Vasiljevic, signed by the 36ers from the Sydney Kings only 48 hours earlier, had 17 points on
debut with his new club.

Vasiljevic was prolific early, firing 10 attempts and scoring 10 points in the first quarter.
</item 17>

<item 18>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
7:35 p.m. — For all of the Rangers' losses, a win tonight with Nathan Eovaldi and Jordan Montgomery in line to start the next two games would put Texas in a
terrific position.

7:18 p.m. — Max Scherzer is also off the World Series roster for Texas. He's been replaced by Brock Burke.

7:07 p.m. — It's being reported that Adolis Garcia is off the World Series roster. His season is over. Ezequiel Duran has been added to the roster.

6:45 p.m. — Look who spent some time together before Game 4? The Diamondbacks are earning Chris Russo's trust.

6:25 p.m. — Bruce Bochy said he's anticipating making a roster decision on Adolis Garcia tonight. Garcia has a moderate oblique strain.

5:10 p.m. — Adolis Garcia is not in the lineup for Texas.
</item 18>

<item 19>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
The Rangers found themselves one strike away from a championship twice in 2011. They couldn't finish the job. On Wednesday night, they'll have a chance to
avenge that painful finish.

Texas found out before Tuesday's Game 4 that slugger Adolis Garcia's season was over, but a talented lineup didn't miss a beat. The Rangers erupted for five
runs in the second inning and five more in the third, bludgeoning Arizona's bullpen to take a 10-0 lead in the blink of an eye.

Corey Seager came through with his third home run of the series, while Marcus Semien drove in five of the Rangers' first 10 runs — including a three-run blast
that put Texas up by double digits.

FAGAN: Three things Diamondbacks need to flip script on World Series

The Diamondbacks have earned a reputation for not backing down, and to their credit, they didn't.
</item 19>

<item 20>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Rangers 11, Diamondbacks 2

10:50 p.m. SACRIFICE FLY — Pham works a long at-bat against Stratton, and it ends in a sac-fly to trim the lead to nine.

10:44 p.m. — Now Walker delivers Arizona's third consecutive single, forcing Bradford out of the game. Chris Stratton is coming in with the bases loaded and one
out.

10:41 p.m. — Moreno follows Carroll with a single of his own. You have to give credit to the Diamondbacks' fans. They're still cheering pretty loudly.

10:40 p.m. — Corbin Carroll has struggled in this series, but he comes up with a one-out single here in the eighth.

10:34 p.m. — Semien strikes out to end the inning for the Rangers.

10:33 p.m.
</item 20>

<item 21>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Hukporti was United’s rock under the basket and a defensive board in the final minute sealed his third double-double from five games this season.

Advertisement

“I think I’ve found my role in the team now, it took me a while because I’m coming off the (achilles) injury and it was a year out,” Hukporti said.

That is vintage Tyler Harvey ????



Can he pull the Hawks back into this one?



Catch the last quarter live on ESPN via Kayo ???? pic.twitter.com/40zoswVyPh — NBL (@NBL) October 20, 2023

“I’ve got it now, I know what my role is and I think I did a great job today.”

Lual-Acuil had a scratchy start, missing his first two free-throws and subbing out to change out of an incorrect pair of shorts, but went on to register 12
points on a minutes restriction.
</item 21>

<item 22>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
“When you’re missing a ton of shots you’ve got to win the offensive rebounding battle and they beat us on that.”

Tasmania burst out to a double-figure lead when they piled on 36 points during the opening period, and the margin blew out to 18 before halftime.

Doyle (12 points), Deng and Jack McVeigh (both 10) all did plenty of damage on the scoreboard in the first half for the visitors, who never trailed. Galloway’s
huge dunk sparked Sydney early in the third period and they cut the margin to three.

Advertisement

But he and Bolden soon exited and Crawford’s scintillating run gave the JackJumpers the upper hand. The Kings are hopeful Galloway will be fit for Saturday’s
trip to take on the Cairns Taipans.

“The doctors may have other plans, but he’s doing alright,” Abdelfattah said.
</item 22>

<item 23>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
But the Sixers went on a 10-0 run straight after the American went off, then moved in front for the first time since the opening quarter.

Sunday Dech nailed a three-pointer to give what was then the 36ers’ biggest lead of the day (seven points).

They never again trailed, clinching the final quarter 27-14.

Advertisement

“Zylan’s a focal point for us in everything that we do, he’s also one of our leaders, one of our best competitors,” Maor said.

“To see him go down like this, I think deflated us.

“New team, new people, new leaders, these are the kinds of things that we need to learn to deal with.”

The 36ers, tipped as possible wooden spooners in the pre-season, have now won three of their past four games.
</item 23>

<item 24>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
The United lead grew to 16 before the JackJumpers showed their trademark fight with a 14-2 run – but they couldn’t quite complete the job.

Harvey’s Hawks buzzer beater sinks Taipans

Illawarra Hawks import Tyler Harvey has sealed an 84-83 upset defeat of the Cairns Taipans with a clutch three-pointer in the final seconds at WIN Entertainment
Centre.

Staring down the possibility of a 1-5 start to the NBL season, last year’s wooden spooners looked intent on staging an ambush on Thursday night as captain Sam
Froling fired early.

But the Taipans chased down a 13-point lead and edged in front in the final quarter, with Patrick Miller (24 points, seven assists) leading the charge.

Advertisement

Miller’s jump shot in the final 10 seconds gave the Taipans a two-point lead that looked as though it could have been match-winning.
</item 24>

<item 25>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
The result was Melbourne’s ninth consecutive home win over New Zealand and gave them a 6-1 record for the season.

The Breakers (1-2) led by six points midway through the third period but ran out of steam in a tough loss that ended a gruelling road trip, which included two
exhibition matches against NBA opposition in the United States.

Advertisement

Zylan Cheatham (30 points) and Parker Jackson-Cartwright (18) threatened to drive the Breakers to a rousing victory until the guard fouled out inside the last
four minutes.

Former NBA forward Anthony Lamb had 15 points and five rebounds on his NBL debut for New Zealand after signing as a replacement for injured import Justinian
Jessup.

But Breakers coach Mody Maor was in no mood to look for positives in his team’s performance.

“We have very high standards for how we want to play and this isn’t it,” Maor said.
</item 25>

<item 26>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
Wilson was intercepted a season-high three times, all of them after halftime. Derek Stingley Jr had the first two picks for the Texans. Rookie CJ Stroud threw
for 274 yards for Houston.

Indianapolis Colts 31-28 Tennessee Titans

Gardner Minshew threw a four-yard touchdown pass to Michael Pittman with 2:31 left in overtime and the Indianapolis Colts (7-5) beat the Tennessee Titans (4-8)
for their fourth straight victory. The Colts had to score a touchdown after Nick Folk made a 46-yard field goal with 4:19 left in overtime to put Tennessee up.
Tennessee lost their first true home game this season and have yet to win consecutive games. The Titans blew a 17-7 lead.
</item 26>

<item 27>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
But lapses in concentration threatened to cost the Hawks.

They invited Cairns back into the game by shooting only one of their last nine attempts from the field in the third quarter, having gone almost four minutes
without scoring from the field in the second.

After the break, a free-throw from Sam Waardenburg tied things up, one of nine occasions in the final quarter alone that scores were level.

It took Harvey’s moment of magic to split the sides late.

“I’m really happy for the guys,” Jackomas said.

Advertisement

“It is a bit of a relief, but we need to move on into being a basketball team now, not the team that’s relieved to win.

“I’m really confident in these guys.”

Cheatham injured as 36ers upset Breakers

The New Zealand Breakers face a nervous wait after losing import Zylan Cheatham to a leg injury in the 97-85 upset loss to the Adelaide 36ers.
</item 27>

<item 28>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Melbourne led by as many as 16 points midway through the fourth quarter on the back of a three ball from Luke Travers (14 points, 13 rebounds), having outscored
the JackJumpers by 78 points to 49 after the first five minutes.

The JackJumpers pulled off a remarkable comeback on Melbourne back in round two and got as close as four points in the final minute, but United held firm for a
fifth straight win to stay on top at 7-1.

Dean Vickerman was celebrating his 300th game coaching in the NBL, and the Melbourne boss was full of praise for his team.

“Tonight was a little bit like my career,” he said.

“We didn’t start great but once we found our rhythm and especially the way we came out of the half and had a great third quarter, and held on down a few players
at the end there. But we held on.”
</item 28>

<item 29>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
NBL heavyweights United only kicked clear from last season’s wooden spooners towards the end of the third quarter following a high-scoring first half at WIN
Entertainment Centre on Friday.

Again sloppy from the field, the Hawks missed nine consecutive shots to finish the third period as United (5-1) opened up a 14-point lead that proved
match-winning.

“We just have these patches against really good basketball teams that let us down,” said Hawks coach Jacob Jackomas.

“The shots weren’t disgusting today, just some little things right now. We said that before with the team is that we need to do all the little things right
against this basketball team and we didn’t.”

Big man Gary Clark (17 points) was one of few Hawks who got his eye in, with imports Tyler Harvey (19 points, six from 16 attempts) and Justin Robinson (nine
points, two from eight) again struggling.
</item 29>

<item 30>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
It was the Western Bulldogs’ eighth loss in a row, and their biggest-ever defeat, and they have just two rounds left to clinch a win this season. They next play
17th-placed West Coast and then top-four side North Melbourne. For the Swans, however, the victory has them challenging for a top-eight spot alongside the likes
of Gold Coast, Geelong, Collingwood, St Kilda and Carlton.

The Swans, who went winless in their debut season last year, were propelled to victory by a Chloe Molloy masterclass. After a five-goal second term, which
included a four-minute burst of three majors, Sydney had already brought up their largest score in an AFLW game by halftime. Swan Chloe Molloy celebrates a
goal. Credit: AFL Photos / Getty Images The Bulldogs held their own in the last quarter, but the damage had already been done. The total was also the biggest
the Dogs have conceded in their history, topping the 83 Melbourne kicked against them in round three.
</item 30>

<item 31>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
“My words during the week were that we’re just not playing good, that showed again tonight,” Perth coach John Rillie said.

“Our offence isn’t functioning very good right now. We’re doing a great job holding teams to scores where we could put enough points on the board to win, in
saying that we’re not doing that.

“That’s certainly something we have to address and resolve here pretty quickly.”

Advertisement

Brisbane, who were on a four-game losing streak, started with the game’s first seven points and were still leading 20-9 by the end of the first quarter.

While the Wildcats had their moments in the second quarter, Brisbane did well to lead 42-36 at the long break.

It was 17-year-old Rocco Zikarsky who stood tall in the paint in the third quarter with Harrison in foul trouble.
</item 31>

<item 32>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
“Lack of focus, missing key players, making mistakes on covers.

“I don’t care where we flew from, what our schedule is, what happened the day before – I care zero. This isn’t the level of execution that we expect from
ourselves.”

Shea Ili (16 points, four assists) was important for Melbourne and Luke Travers finished with 16 points, including 15 in the first half.

Sixers, Phoenix continue to rise

Advertisement

The Adelaide 36ers have told each other some hard truths before responding in style to heap more pressure on the Perth Wildcats with their 89-78 victory.

In the other NBL match on Saturday, South East Melbourne Phoenix made it three straight wins, beating the Bullets 96-73 as Alan Williams led the way against a
side looking lost without the suspended Aron Baynes.
</item 32>

<item 33>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Robinson was one of three Hawks to foul out, alongside big men Sam Froling and Lachlan Olbrich.

Advertisement

Despite Illawarra’s shooting issues, United gave up more first half points (51) than in any other of their games this season.

The Hawks dominated the offensive glass (18-10) and punished United with 21 points from turnovers.

But they finished the day shooting at 38 per cent from the field to United’s 53, which made things difficult, especially when United locked the paint down in
the third quarter.

“It took us a little bit of time to wake up with their physicality and the way they got after it,” said United coach Dean Vickerman.

NBL champion Lual-Acuil returned from a wrist injury for the first minutes of his United comeback, while NBA hopeful Hukporti (21 points, 10 rebounds) shone for
the visitors.
</item 33>

<item 34>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Advertisement

But their hard work was undone when Creek, who helped himself to 13 points for the term, drained an uncontested three on the three-quarter-time buzzer to push
Phoenix out to 77-65, before Williams and Browne continued on their merry way in the fourth.

“Disappointing – that’s what that was,” Sixers coach CJ Bruton said.

“Our effort left, our communication left, and everyone was a step too slow.”

The Phoenix rose to 3-3 with their second straight win, while Adelaide (1-5) remain anchored to the bottom of the ladder.

CJ claims Kings didn’t look after DJ

Adelaide coach CJ Bruton has accused Sydney of not looking after Dejan Vasiljevic, as the war of words between the 36ers and Kings over the sharpshooting guard
escalated.

Vasiljevic, a two-time championship winner with Sydney, had originally been released from his Kings contract to chase his NBA dream.
</item 34>

<item 35>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
But Goulding caught fire to lead United to a 52-51 at the main break.

Defence was key in the second half as both sides tightened up, with Melbourne holding the visitors to just 15 points in the final period.

Travers returned after half-time, finishing with six points and a game-high 11 rebounds.

Advertisement

Ariel Hukporti retained his spot in Melbourne’s starting five ahead of Jo Lual-Acuil Jr and impressed with seven points and 10 rebounds, including four on the
offensive end.

Bullets ride late luck to win over Tasmania

Nathan Sobey has peeled off a game-high 28 points as Brisbane survived a late Tasmania fightback to continue their NBL resurgence with a tense 90-87 win.
</item 35>

<item 36>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Gun import Jordon Crawford has exploded late to lead the Tasmania JackJumpers to a club-record score in a 105-95 NBL road win over the defending champion Sydney
Kings.

The American guard opened the final period at Qudos Bank Arena on Sunday with four consecutive three-pointers and scored all of his team’s points on a stunning
14-2 run.

It gave the JackJumpers a game-high 19-point lead and just about put the result to bed after Sydney had lost Jaylin Galloway (shoulder) and Jonah Bolden (fouled
out).

Facebook Twitter Whatsapp Reddit Email Share

The Kings never gave up but could not close the gap as Crawford finished with a game-high 32 points.

Fellow import Milton Doyle and Majok Deng each scored 17 for Tasmania, who recorded their second win over Sydney in as many attempts this season.

“I had a couple of opportunities where I’m open and I shot the ball,” Crawford said.
</item 36>

<item 37>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Cummings scored at will in the second stanza before Creek inspired a 16-0 third-quarter burst for the home side, whose advantage swelled to 80-54.

NZ reverted to a zone defence and centre Mangok Mathiang impacted at both ends as the Breakers went 17-2 either side of three-quarter-time to haul themselves
back into the contest.

Quicksilver Cartwright-Jackson poured in 10 points inside three minutes to reduce the margin to three points down the stretch before Williams’ hook and Browne’s
free throw iced it narrowly.

“It was frustrating to see the lead dwindle,” Phoenix coach Mike Kelly said. “But it’s a win. The guys are going in the right direction. “I’m not disappointed,
I’m stoked.”
</item 37>

<item 38>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Electrifying American point guard Parker Jackson-Cartwright (33 points, eight assists) and Finn Delany (21 points) were instrumental in the 32-19 fourth-quarter
fightback from the Breakers, who were brave despite succumbing to their fourth successive defeat.

“We were one lucky bounce away from winning this game,” NZ coach Mody Maor said. “Our guys are doing everything they can and everything I ask of them everyday.
“They are working as hard as can be. Our fans should be proud of the level of effort our guys put in.”

Advertisement

They were without import power forward Zylan Cheatham, who suffered a broken foot in last Thursday’s loss to Adelaide, and Williams duly proved a beast in the
low block against the undersized Anthony Lamb.

Behind Williams’ dominance and Browne’s ball-handling and playmaking wizardry, the Phoenix pulled ahead 31-21 at quarter-time.
</item 38>

<item 39>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
😱



📺: FOX pic.twitter.com/83qi1EGjO2 — FOX Sports: MLB (@MLBONFOX) November 1, 2023

Rangers 7, Diamondbacks 0

9:08 p.m. 2-RUN DOUBLE — Who needs Adolis Garcia? Jankowski comes through with a massive 2-run double and puts the Rangers up 7-0. Texas is all over the
Diamondbacks' bullpen.

The Rangers tack on two more runs 😳



📺: FOX pic.twitter.com/AWYICKRMiq — FOX Sports: MLB (@MLBONFOX) November 1, 2023

9:06 p.m. — Luis Frias strikes out Taveras and has a chance to wiggle out of this against Jankowski.

9:03 p.m. — Disaster. Christian Walker had a chance to turn two but couldn't hold onto the ball.
</item 39>

<item 40>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Without Miller running the point, the home side’s offence suddenly looked shaky in the third term as Sydney briefly took the lead on a Hogg triple.

The undermanned Taipans responded with a 15-0 burst either side of three-quarter time, highlighted by Swedish young gun Bobi Klintman’s thunderous dunk down the
middle over rival Next Star Alex Toohey.

Down by 14, Sydney closed the gap to four points before unsportsmanlike fouls against Denzel Valentine and Makuach Maluach ended their revival.

Lamenting “the defensive mistakes that we made”, Kings coach Mahmoud Abdelfattah added: “They made more plays than we did, they got to the 50/50 balls and they
stuck together.

“Kudos to them, they deserved it.”
</item 40>

<item 41>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Advertisement

But when the Washington Wizards waived him just before pre-season training camp, the 26-year-old decided to return to the NBL – signing with the Sixers on
Tuesday, which didn’t please Sydney’s powerbrokers.

“We originally amended the contract in good faith and completed our roster with the understanding that ‘DJ’ (Vasiljevic) would play internationally this
season,” Kings chief executive Chris Pongrass said.

“We are disappointed with how this has been handled and another NBL team’s role in this process.”

Australian basketball legend and Kings co-owner Andrew Bogut chimed in on X where he posted, in part, that Sydney had granted Vasiljevic a release “after he
told us he wanted to ‘chase his NBA dream’, not his NBL dream with another club”.
</item 41>

<item 42>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
The @Rangers came out swinging!



📺: FOX pic.twitter.com/Je43lpXXMi — FOX Sports: MLB (@MLBONFOX) November 1, 2023

8:37 p.m. — Taveras walks, and Travis Jankowski quickly singles up the middle to give the Rangers runners on first and second with two outs. Semien is up with a
chance to extend Texas' lead.

Rangers 1, Diamondbacks 0

8:35 p.m. WILD PITCH — Jung scores on a ball that gets away from Moreno! Castro's pitch in the dirt took a bad bounce, and there was no play at the plate. The
Rangers lead early.

The @Rangers strike first in Game 4!



📺: FOX pic.twitter.com/E5FCruQby7 — FOX Sports: MLB (@MLBONFOX) November 1, 2023

8:33 p.m.
</item 42>

<item 43>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
“I don’t want to discredit Illawarra (but) during the game, I felt like we were better-equipped to close it out, but we didn’t and Illawarra did. It’s the one
that got away.”

Nine first-quarter points from Froling helped the Hawks to a nine-point lead at the first change.

Froling (16 points, 13 rebounds) had his double-double with seven minutes remaining in the third quarter.

But Cairns did a better job at targeting him later on, keeping the rangy centre scoreless in the second half.

“He had a great game,” Jackomas said.

Advertisement

Import Justin Robinson, who had struggled from the field to begin the season, hit a three that forced a timeout and restored a game-high 13-point lead in the
third quarter.

But lapses in concentration threatened to cost the Hawks.
</item 43>

<item 44>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
A third straight defeat for the Wildcats has them struggling at 2-4 this season.

Coach John Rillie is focused know they aren’t playing well and the improvement needs to start offensively.

“We’re not playing good basketball at this point in time,” Rillie said.

“An area we need to improve on is our offence. That’s where we have to find some type of rhythm and we’ve yet to do that in these last couple of games.

Advertisement

“The game’s played at both ends and you need to find a rhythm to generate some natural enthusiasm, and we haven’t been able to do that for good stretches.”

Brisbane coach Justin Schueller always knew losing his superstar centre Baynes with a five-game suspension was going to be challenging, but that was magnified
on Saturday night.
</item 44>

<item 45>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
McVeigh (18 points) and Deng (17) gave strong offensive contributions for Tasmania, who lost Marcus Lee for the final few minutes after the starting centre
fouled out.

Taipans import injured in win over Kings

A nasty back injury to first-year import sensation Patrick Miller has marred the Taipans’ otherwise impressive 87-80 win over Sydney at the Cairns Convention
Centre.

Miller, who entered Saturday night’s clash ranked second in the NBL in scoring and fourth in assists, had the hosts in control before an explosive drive to the
bucket ended with him crashing to the floor, 1:09 out from halftime.

The American’s head whip-lashed onto the floor before he got up gingerly and walked slowly to the bench holding his lower back, unable to continue.
</item 45>

<item 46>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Ex-Taipan Kouat Noi (18 points) top-scored for the visitors, while Jaylen Adams (13) and DJ Hogg (13) – playing against his former side in his long-awaited
debut for his new team following a shoulder injury – got on the scoresheet, but both shot under 30 per cent, embodying the Kings’ rocky evening.

The two-time reigning champions were all at sea early, out-rebounded 18-6 in the opening term while missing their first 15 three-pointers.

Cairns boosted their 26-20 quarter-time buffer to 12 points shortly before Miller’s night ended in stomach-churning style.

Advertisement

The injury left their backcourt stocks further depleted, with Taran Armstrong (foot) and captain Tahjere McCall (family reasons) already missing.
</item 46>

<item 47>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Vasiljevic, fronting the press as a 36er for the first time on Wednesday, fired back at the Kings, saying “they made me look like a villain, they made Adelaide
look like the villain”.

But on Thursday night, Bruton called for Sydney to “move on”.

Advertisement

“I’ve only got my perspective – you (Kings) had the chance to have him, you chose not to have him,” he said.

“He’s moved on. Move on.

“If you wanted to do something more, look after the kid.

“Talk to him, championship ceremony or whatever … but that’s on them (Sydney).

“That’s not on us or me.”

Vasiljevic scored 17 points in his Adelaide debut on Thursday, including 11 in a productive first quarter, but he couldn’t prevent the bottom-placed Sixers from
suffering a 102-85 loss to South East Melbourne Phoenix.
</item 47>

<item 48>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
“Kudos to them, they deserved it.”

Advertisement

Phoenix hold off fast-finishing Breakers

South East Melbourne Phoenix have survived a massive late scare to clinch a tense 103-100 victory over the fast-finishing New Zealand Breakers at John Cain
Arena.

The Phoenix were eyeing off a percentage pile-on when they led by a whopping 26 points on Saturday before the bottom-placed, injury-hit Breakers produced a
brave rearguard to almost pinch a miracle.

The Phoenix’s big four – Alan Williams (21 points, 13 rebounds), Mitch Creek (20 points), Gary Browne (18 points, eight assists) and Will Cummings (16 points,
all in the first half) – led the way but the final stages got too close for comfort.
</item 48>

<item 49>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Sobey and Smith then knocked down shots as the Bullets lead ballooned to 20.

The Wildcats did make a charge with a Pinder-inspired 11-0 run in the fourth to cut the deficit to three, but the Bullets answered with strong inside finishes
from Harrison and Bannan to secure the win.

United flex muscles in road win over JackJumpers

Melbourne United have had to withstand a hot start and finish from the Tasmania JackJumpers but in between were outstanding on the way to a 90-82 victory in the
NBL.

Advertisement

The league’s top two teams locked horns at a sold out MyState Bank Arena on Friday night and it was the JackJumpers who raced out of the blocks with a 17-4
start, but United took control from there.
</item 49>

<item 50>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
In Adelaide, the 36ers responded to a disappointing loss on Thursday night, also at home to the Phoenix, and handed the Wildcats a third straight defeat with
their 11-point win.

Sitting in bottom spot with one win from five games coming into the macth, the players got together to draw a line in the sand.

It certainly worked and their effort, energy and desperation was dramatically improved against Perth, but so was the execution and a focus on getting Isaac
Humphries more involved inside.

He put up 26 points and eight rebounds in a match-winning performance but the shortening of the rotation to use just eight players from coach CJ Bruton worked
too.

Advertisement

“We met as a playing group yesterday and talked through a lot of stuff,” Humphries said.

“We just wanted to come out today and put into action everything we talked about.

“We executed what the coaches needed from us tonight and we executed what we, as a playing group, wanted to execute as well.”
</item 50>
=== END ITEM id=8263b6f5a8954798 ===
