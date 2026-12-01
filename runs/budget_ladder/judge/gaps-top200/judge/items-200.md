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

=== ITEM id=b0e30e3110a14b51 ===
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
</item 1>

<item 2>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Bridie Hipwell kicked the only goal of the third quarter to give Hawthorn a game-high nine-point lead. Loading Richmond rebounded in the last term, with
Courtney Jones ending Hawthorn’s three-goal run with her first touch of the night, cutting the margin to three points. Dogged by inaccuracy in front of goal,
Yassir reduced the deficit to a single point before finally breaking through on her third attempt. That put the Tigers ahead by six points with 11 minutes left,
before Caitlin Greiser sealed the win with a massive goal from 45 metres.
</item 2>

<item 3>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
“He’s going to see double-teams down there so once we get our spacing right and our cutting right to play off that, he’s going to be a weapon,” Vickerman said.

Projected NBA draft lottery pick AJ Johnson had his best Hawks game yet, but was again short on opportunities.

The teenager set the crowd alight with his first NBL three-pointer just after quarter time and sent a dime through traffic that led to a Gary Clark jam on
transition soon afterwards.

Advertisement

Creek swamps Sixers for Phoenix

A powerful second quarter propelled South East Melbourne Phoenix to a clinical 102-85 NBL victory against the Adelaide 36ers at the Adelaide Entertainment
Centre.

The Phoenix pummelled the Sixers 28-14 in the second term on Thursday night to put the game out of the home side’s reach.
</item 3>

<item 4>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Was impossible to contain during this year’s National Championships booting 14 majors in four matches for Victoria Metro to top the goal kicking. He also
averaged 12.2 disposals and was rewarded with All Australian selection. He further expanded his game by spending more in the midfield and across half back for
the Eastern Ranges and averaged 20 disposals while kicking 11 goals in nine matches in the Coates Talent League.

Weapon: Speed, agility and leap

AFL player comparison: Shai Bolton (Richmond)

Advertisement

This is just what Nick Watson does ????
</item 4>

<item 5>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Michael Prior guided West Coast to a gutsy win. Credit: Getty

Aisling McCarthy and Amy Franklin drew first blood for West Coast within the opening five minutes, while the hosts were kept goalless. The Bombers only added
three behinds in the second term and the Eagles failed to score as the blustery conditions took their toll on the game. West Coast’s Kellie Gibson broke the
goal drought with the only major of the third quarter, before the home side came to life with the wind at their backs in the final term, with skipper Bonnie
Toogood and Amber Clarke reducing the margin to four points. Toogood continued to pepper the scoreboard, but the Eagles held on to secure a rare victory. “We’ve
had a horror week back at home, and it’s been really bloody tough on all of us, and Mick as well. I’m just really proud of the girls,” West Coast captain Emma
Swanson said post-game on the broadcast. “I can name the whole team.
</item 5>

<item 6>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
We’ve seen the Buffalo Bills incur devastating injuries. Here we’ll address 10 teams with the shortest Super Bowl odds, running through what I think and what
NFL insiders have to say.

The full Pick Six menu this week:

• Unanswered questions for contenders

• When “playing to win” goes too far

• Championship roster, rookie kicker

• Do they make wristbands for coaches?

• Giants, Vikings and winning too soon

• Two-minute drill: Wackiest win in a while

GO DEEPER The Eagles' 'tush push' play is taking over the NFL. But is it working?

1. Where do the top 10 current Super Bowl contenders stand one-third of the way through the season? Let’s hit key questions facing the Chiefs, Eagles, 49ers,
Bills, Bengals, Cowboys, Ravens, Lions, Dolphins and Jaguars.

You can scroll through the latest Super Bowl future odds from BetMGM below.

• San Francisco 49ers: What do they have in Purdy?
</item 6>

<item 7>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Cummings scored at will in the second stanza before Creek inspired a 16-0 third-quarter burst for the home side, whose advantage swelled to 80-54.

NZ reverted to a zone defence and centre Mangok Mathiang impacted at both ends as the Breakers went 17-2 either side of three-quarter-time to haul themselves
back into the contest.

Quicksilver Cartwright-Jackson poured in 10 points inside three minutes to reduce the margin to three points down the stretch before Williams’ hook and Browne’s
free throw iced it narrowly.

“It was frustrating to see the lead dwindle,” Phoenix coach Mike Kelly said. “But it’s a win. The guys are going in the right direction. “I’m not disappointed,
I’m stoked.”
</item 7>

<item 8>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
A competitive type who has a good natural leap and is very strong overhead. He had an excellent year at under-18 level for Central District where he averaged
21.8 disposals and 5.9 marks across nine matches. He was also one of South Australia’s better players at the National Championships. Is eligible to join
Hawthorn under the father-son rule as the son of Luke McCabe who played 138 games for the Hawks from 1995 to 2004.

Weapon: Overhead marking

AFL player comparison: Jordan Ridley (Essendon)

Advertisement

Colby McKercher

State: Tasmania

State League Club: Tasmania Devils

Community Club: Launceston

Date of Birth: 12/04/05

Height: 180cm

Had an outstanding year which included winning the Coates Talent League’s Morrish Medal and finishing runner-up in the Larke Medal at the National
Championships.
</item 8>

<item 9>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Played all four games for Victoria Metro at the National Championships and was his team’s best player in the loss to the Allies, while also shining with 22
disposals in the win over Western Australia. Across his 16 matches with the Eastern Ranges in the Coates Talent League he averaged 19.4 disposals to be one of
their most consistent players during their run to the grand final. Recorded a slick time of 2.92 seconds on the 20m sprint during the national Draft Combine
highlighting his dazzling acceleration and backed it up by recording 6:28 for the 2km time trial which demonstrated a combination of elite speed and endurance
which are essential to play on the wing.

Weapon: Elite speed and ball use

AFL player comparison: Nick Martin (Essendon)
</item 9>

<item 10>
2023 NFL Week 11 injury roundup: Rams WR Cooper Kupp, Seahawks RB Kenneth Walker III among stars to exit (CBSSports.com, 2023-11-19T23:51:49+00:00)
Smith did return, however, for the final drive of the game in the losing effort. Head coach Pete Carroll said that Smith will "make it back." When asked if that
means for Thursday's matchup against San Francisco, the coach said, "I would think so."

Sam Howell (Commanders) received medical attention on the sidelines after enduring several hard hits to the upper body on a touchdown run against the Giants. He
was quickly cleared of a potential concussion, however, and remained in the game. Veteran journeyman Jacoby Brissett is Washington's backup.

RB

Aaron Jones (Packers) suited up against the Chargers despite a lingering hamstring issue, only to manage just five carries before suffering a knee injury. The
former Pro Bowler needed help to leave the field and was then carted to the locker room, replaced by A.J. Dillon.
</item 10>

<item 11>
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
</item 11>

<item 12>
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
</item 12>

<item 13>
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
</item 13>

<item 14>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 03.21 GMT Final thoughts Okay, we officially have a series! Assuming one has no rooting interest in either of the remaining teams, there’s no
greater start to a World Series than a split in the first two games. A 1-1 split is an ideal situation for the casual fan as it usually portends a longer
series. It is, of course, a less than ideal situation for the Rangers. Today, their weaknesses were exposed and they know their two-game home stand could have
gone worse: they needed plenty of late-inning drama just to pull off a come-from-behind win in Game 1. What happens next is anybody’s guess. The World Series
heads to Arizona for Monday’s Game 3 where Rangers’ Max Scherzer and the Diamondbacks’ Brandon Pfaadt are currently penciled in as the probable starters. Stay
tuned to the Guardian for further coverage of the 2023 World Series as it develops but this will wrap up today’s Game 2 liveblog.
</item 14>

<item 15>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Conversely, the score was the most the Saints have conceded in any quarter this season.

Aine Tighe set the tone for the Dockers with a brilliant goal less than 30 seconds into the first quarter, followed by two majors from Gabby O’Sullivan and
another by Angelique Stannett. Ella Friend slotted a much-needed goal for the visitors to make it 4.2 (26) to 1.3 (9) at quarter-time. With less than a minute
till the long break, captain Hayley Miller (two goals) kicked the only major of the second quarter to give Fremantle a comfortable 26-point lead at half-time.
Despite two goals from Tyanna Smith and J’Noemi Anderson in the second half, the Saints struggled to eat into the deficit. Fremantle (4-4) face reigning
premiers Melbourne next, before finishing the season against 11th-placed Sydney.
</item 15>

<item 16>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Weapon: Height and speed

AFL player comparison: Max Gawn (Melbourne)

"He's got the most upside of any player in our state."



You're going to want to learn more about South Australian Taylor Goad, a 206cm ruckman that is seriously quick.https://t.co/KztP0FJ4wL — AFL (@AFL) November 6,
2023

Advertisement

Phoenix Gothard

State: NSW/ACT

State League Club: Murray Bushrangers

Community Club: Albury

Date of Birth 07/09/05

Height: 178cm

A small forward who came to prominence with his creative forward play for the Allies in their unbeaten National Championship-winning run, where he was a
livewire at ground level and averaged 10.3 disposals, three tackles and a goal a game.
</item 16>

<item 17>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
They need Matthew Stafford to help save face the rest of the way or the season will look a lot like 2022.

27. Tennessee Titans 3-6 (27)

Will Levis is going through rookie lumps after his dazzling debut as the brutal offensive line woes exacerbated by injuries are getting to him and the entire
Titans offense. The Titans still need to keep starting him, because they can't overcome those systemic problems or those in overall pass defense.

28. Chicago Bears 3-7 (29)

The Bears don't care how they win, but they should be pleased their running game and defense bailed out their limited passing game with Tyson Bagent to secure
another win in Week 10. They will hope to finish strong with Justin Fields soon.

29. Arizona Cardinals 2-8 (32)

The Cardinals got an immediate spark for their offense with Kyler Murray and James Conner back.
</item 17>

<item 18>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
Travis Janowski will take his place in right field.

10:15 p.m.: Top of 8th — Luis Frias does his job, sending down the Rangers' top of the order with ease. Marcus Semien grounded out to second, Corey Seager
struck out swinging and Adolis Garcia flew out to center. Something to monitor: Garcia came up holding his left side after the swing that ended the inning.

Adolis Garcia is coming out of the game following an apparent injury. pic.twitter.com/m5LV1b4QEX — The Sporting News (@sportingnews) October 31, 2023

10:10 p.m.: Top of 8th — RHP Luis Frias is in for Kyle Nelson after one inning of work.

Seventh inning: Rangers 3, Diamondbacks 0

10:07 p.m.: Bottom of 7th — Josh Sborz battles through to get out of a jam!
</item 18>

<item 19>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
9:17 p.m. — At least Ketel Marte showed up for the Diamondbacks tonight. He's 2-2 after a double off of Heaney.

9:16 p.m. — Perdomo grounds out up the middle for the second out of the inning.

9:15 p.m. — Emmanuel Rivera opens the bottom of the third with a lineout.

Rangers 10, Diamondbacks 0

9:09 p.m. 3-RUN HOME RUN — This is ugly, ugly, ugly for Arizona. Marcus Semien blasts a 3-run home run to put the Rangers up by double-digits, and an Arizona
bullpen that has been so great in this postseason is getting bludgeoned.

A 3-RUN HOMER FROM SEMIEN MAKES IT 10-0 @Rangers! 😱
</item 19>

<item 20>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
Adams and McStay – who arrived from the Lions in the off-season as an unrestricted free agent – leaned on each other to cope with the difficult moment, and
needed some privacy to deal with their personal misfortune before they could share in the team’s raucous celebrations. McStay may need as many as eight weeks to
recover from the high-grade medial collateral ligament strain he suffered in the club’s preliminary final win. Collingwood’s injured recruit Dan McStay at
training before the grand final. Credit: Eddie Jim “We shed a few tears and a bit of emotion, then we brushed it off and said, ‘Let’s get on with it and go
celebrate with the boys’. It was a great night,” Adams said. John Noble was another sad story, playing every game in the home-and-away season, only to be
dropped for Collingwood’s qualifying final clash with Melbourne and never forcing his way back in.
</item 20>

<item 21>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Jake Browning starts, but we have no real idea what he can do. The Steelers defense is good. We know that. The Steelers fired offensive coordinator Matt Canada
this week to hopefully liven up the offense. Kenny Pickett needs to play better now. He will here as the Steelers take it.

Pick: Steelers 23, Bengals 21

Sunday, 1 p.m. ET (CBS, Paramount+)

This is for first place in the division, with the Texans owning the Jaguars in recent years, winning 10 of 11 and blowing them out earlier this year. But the
Jaguars got back on track last week and Trevor Lawrence played well. That will continue here as the Jaguars take command of the division.

Pick: Jaguars 27, Texans 23

If you want a more analytical approach to your NFL picks, then I highly suggest that you check out the SportsLine Projection Model, which has been on fire this
year.
</item 21>

<item 22>
Prisco's Week 12 NFL picks: Jaguars beat Texans in AFC South battle, Saints get key divisional win vs. Falcons (CBSSports.com, 2023-11-23T21:30:38+00:00)
Dak Prescott plays well again. Cowboys roll.

Pick: Cowboys 32, Commanders 16 (Result: Cowboys 45-10)

Thursday, 8:20 p.m. ET (NBC, fubo)

This is a huge division game for two teams that have had a good rivalry over the past decade. The Seahawks are coming off a bad loss to the Rams, while the
49ers are coming off two dominant victories. Geno Smith is banged up, so his health is key. The 49ers have the look of a Super team again. They show it here.

Pick: 49ers 28, Seahawks 19 (Result: 49ers 31-13)

Friday, 3 p.m. ET (Amazon Prime Video)

This Friday game the day after Thanksgiving isn't what it was expected to be with the Jets being an offensive disaster.
</item 22>

<item 23>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
That'll end the inning. A quick momentum shift back to the Rangers after the leadoff Marte single.

8:21 p.m. — Another strikeout for Heaney, who gets Moreno. The Diamondbacks are making him work, but he's getting the job done early.

8:18 p.m. — Heaney bounces back with a strikeout of Corbin Carroll.

8:15 p.m. — Ketel Marte's hitting streak reaches 20 as he singles up the middle to lead off the bottom of the first.

20-game postseason hitting streak for Ketel Marte 👏



📺: FOX pic.twitter.com/GJoEF1GVKj — FOX Sports: MLB (@MLBONFOX) November 1, 2023

8:12 p.m. — Carter flies out, so Mantiply gets through a scoreless first inning.
</item 23>

<item 24>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Weapon: Consistent high-level performances

AFL player comparison: Andrew Brayshaw (Fremantle)

Ari Schoenmaker

Pronunciation: Show-en-maker

State: Tasmania

State League Club: Tasmania Devils

Community Club: Launceston

Date of Birth: 07/01/05

Height: 194cm

Left-footed tall defender who reads the game exceptionally well, is a good interceptor and prodigious kick of the ball. Had a very impressive back half of the
year, which included being selected for the Allies in their final two matches of the National Championships. He also showed the ability to play on the wing and
averaged 27 disposals at 75 percent efficiency as well as 5.9 marks and 9.6 rebound 50s in his eight matches with the Tasmania Devils in the Coates Talent
League to be one of their most impressive performers.
</item 24>

<item 25>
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
</item 25>

<item 26>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
They can win with offense or defense. Dan Campbell is coach of the year.

4. San Francisco 49ers 6-3 (8)

The 49ers had a surprise offensive get-well game in Jacksonville with Brock Purdy leading the way and all his key supporting weapons doing damage, even without
Christian McCaffrey scoring. The biggest development was the defense going back to dominating a good offense.

5. Baltimore Ravens 7-3 (2)

The Ravens' offense is just fine with the running and passing of Lamar Jackson, but he still can't afford to make big mistakes, which he did vs. the Browns. The
defense needs to pick up the pieces, too, stat, ahead of facing the Bengals on a short week.

6. Miami Dolphins 6-3 (6)

The Dolphins got a much-needed bye to figure out how to beat the better teams in the league.
</item 26>

<item 27>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Comeback kings Richmond take the points in Cairns A late goal by Emelia Yassir has helped Richmond to their first win in four games, putting their AFLW finals
campaign back on track with an 11-point victory over Hawthorn. Tight tussle: Richmond’s Emelia Yassir is tackled. Credit: Getty Images Separated by one point at
half-time and down by nine points entering the last quarter, the Tigers pulled off a 6.5 (41) to 4.6 (30) victory to keep their finals hopes alive at Cazaly’s
Stadium in Cairns on Friday night.

Hawthorn were limited to just one point in the decisive final quarter. Midfield duo Monique Conti (35 disposals, seven clearances) and Grace Egan (28, 5) were
typically influential for Richmond, while Hawthorn were led by Emily Bates (18, four) and Jasmine Fleming (18, one). “Richmond were just absolute beasts,
especially their midfielders.
</item 27>

<item 28>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
the Bills, vs. 49ers and at the Cowboys in the next four. They still look like the conference team to beat as they have proved they still win in many ways
around Jalen Hurts.

2. Kansas City Chiefs 7-2 (3)

The Chiefs had a pretty good week off given they jumped back into the AFC's top seed and home-field advantage spot with the Ravens losing. They already are
rolling defensively and expect them to figure out a lot more around Patrick Mahomes after the key Andy Reid bye.

3. Detroit Lions 7-2 (5)

The Lions are becoming like the Eagles, and that's what makes them the second-best team in the NFC. They can win shootouts with Jared Goff, Amon-Ra St. Brown
and their passing game. They also can dominate with the running game. They can win with offense or defense. Dan Campbell is coach of the year.

4.
</item 28>

<item 29>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.20 GMT Diamondbacks 4-1 Rangers, top 8th To be fair, that’s not a terrible bunt, again it’s a situation where one more run might put this one out
of reach. It’s also weird because Stratton doesn’t seem sharp. He gets ahead of Thomas 0-2 and just can’t put him away. Thomas works a full count and then
starts to foul off fastballs to stay alive. On pitch number nine, however, Stratton gets him to look at a curve that just hits the corner for strike three.
That’s now two out with a runner on second. The announcers note that this was the first time an Arizona hitter struck out this game, which is maybe the number
one reason why the Diamondbacks are in front.
</item 29>

<item 30>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
He got both Lourdes Gurriel Jr. and Alek Thomas to strike out swinging, leaving Tommy Pham stranded on second.

10:03 p.m.: Bottom of 7th — Christian Walker grounded out to second to start the inning but Tommy Pham injected some life in the Diamondbacks' crowd with a
double to deep center. Lourdes Gurriel Jr. is coming to the plate with Alek Thomas on deck.

10:00 p.m.: Bottom of 7th — Jon Gray was rolling, but Bruce Bochy will elect to turn to RHP Josh Sborz for the bottom of the 7th. Gray was fantastic in a
surprise relief appearance, delivering three scoreless innings with three K's and just one hit allowed.

9:58 p.m.: Top of 7th — Kyle Nelson sends the Rangers down in order. Nathaniel Lowe took him deep to the warning track but Lourdes Gurriel Jr.
</item 30>

<item 31>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
The defense can't tolerate those mistakes with all of its injuries.

16. Las Vegas Raiders 5-5 (22)

The Raiders are hot, having won two consecutive games for interim coach Antonio Pierce, bringing up flashbacks to the playoff push they made with Rich Bisaccia
in 2021. They are right back in the AFC wild-card race with the Dolphins, Chiefs, Vikings ahead.

17. New Orleans Saints 5-5 (15)

The Saints will go into a bye not knowing what do at quarterback. with Derek Carr further hurting his right shoulder and needed to be checked for a concussion.
Jameis Winston did provide a spark, too little too late at Minnesota. But the division lead is precarious with poor QB play overall.

19. Indianapolis Colts 5-5 (19)

The Colts stopped scoring at least 20 points in every game during their ugly, run-heavy victory in Germany vs. the Patriots.
</item 31>

<item 32>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Onto the bottom of the sixth.

9:59 p.m. — Ryne Nelson is doing his part, at least. He's retired the first eight hitters he's faced with Seager now coming to the plate.

9:53 p.m. — The middle of the fifth inning is MLB's annual Stand Up to Cancer tribute. A fantastic moment at Chase Field.

Tonight, we come together to Stand Up To Cancer. pic.twitter.com/uFwnMBu47t — FOX Sports: MLB (@MLBONFOX) November 1, 2023

9:52 p.m. — Heaney is through five innings of one-run ball for the Rangers, who lead 10-1.

9:51 p.m. — Marte is retired for the first time tonight on a ground ball that moves Perdomo over to second.

9:49 p.m. — Perdomo works a one-out walk against Heaney, who's up to 76 pitches.
</item 32>

<item 33>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
5:10 p.m. — Adolis Garcia is not in the lineup for Texas. Travis Jankowski takes his place, although Garcia told ESPN's Buster Olney in the clubhouse that he's
"good."

4:45 p.m. — Emmanuel Rivera is replacing Evan Longoria in the Diamondbacks' lineup for Game 4.

Rangers vs. Diamondbacks Game 4 start time

Date: Tuesday, Oct. 31

Tuesday, Oct. 31 First pitch: 8:03 p.m. ET (5:03 p.m. local time)

8:03 p.m. ET (5:03 p.m. local time) Location: Chase Field, Phoenix

First pitch for Game 4 of the 2023 World Series between the Rangers and Diamondbacks is set for 8:03 p.m. ET.

How to watch the 2023 World Series

Channel: Fox (U.S.)
</item 33>

<item 34>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
“I had a couple of opportunities where I’m open and I shot the ball,” Crawford said. “Marcus (Lee) and Majok were setting great screens and in order for me to
get those shots, them guys have to get me open.

“They did a hell of a job in doing that and it was a team effort. The ball was hot, the ball was moving and everybody contributed today.”

Advertisement

Sydney only had themselves to blame for the loss as they went 10-of-37 from three-point range.

Jaylen Adams (18 points, 10 rebounds) and Jordan Hunter (16, five) couldn’t lift the Kings over the line.

“Sometimes you just miss shots,” Kings coach Mahmoud Abdelfattah said.

“We’ve been practising these for the last two-and-a-half months, we got some great looks and at the end of the day that’s the difference.
</item 34>

<item 35>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
23 Rangers at Astros* 8:03 p.m. Fox or FS1 TEX 11, HOU 4 (TEX wins, 4-3)

*If necessary

National League

Wild card series

Date Result Oct. 3 Diamondbacks 6, Brewers 3 Oct. 3 Phillies 3, Marlins 1 Oct. 4 Diamondbacks 5, Brewers 2 Oct. 4 Phillies 7, Marlins 1

Division Series

Date Result Oct. 7 PHI 3, ATL 0 (PHI, 1-0) Oct. 7 ARI 11, LAD 2 (ARI, 1-0) Oct. 9 ATL 5, PHI 4 (Tied 1-1) Oct. 9 ARI 4, LAD 2 (ARI, 2-0) Oct. 11 PHI 10, ATL 2
(PHI, 2-1) Oct.
</item 35>

<item 36>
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
</item 36>

<item 37>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
Carr was hurt on a penalized hit by Bruce Irvin. New Orleans fell to 5-7, behind first-place Atlanta in the NFC South.

Kansas City Chiefs 19-27 Green Bay Packers

The Green Bay Packers picked up their fourth win in five games as they beat the defending Super Bowl champions. The 6-6 Packers are now in the NFC wildcard
places after Sunday night’s win.

Denver Broncos 17-22 Houston Texans

Nico Collins had a career-high 191 yards receiving and a fourth-quarter touchdown, and Jimmie Ward intercepted Denver’s Russell Wilson in the end zone with nine
seconds left to left to help the Houston (7-5) Texans hold on for a win over the Broncos. Ward leapt in front of intended receiver Lucas Krull to secure the
fourth victory in five games for Houston and snap a five-game winning streak for Denver (6-6). Wilson was intercepted a season-high three times, all of them
after halftime.
</item 37>

<item 38>
Jets vs. Raiders live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-12T23:30:03+00:00)
For the Jets, it marked a second straight game without a touchdown, and gives them their second consecutive loss before hitting the road to face the Bills in
Week 11.

MORE: Revisiting Antonio Pierce's NFL playing career

Sporting News tracked all the scores and highlights from Jets vs. Raiders on "Sunday Night Football." Check out all of the key moments you might have missed.

Jets vs. Raiders final score

1 2 3 4 F Jets 6 3 0 3 12 Raiders 3 3 3 7 16

Jets vs. Raiders results, highlights from 'Sunday Night Football'

(All times Eastern)

Fourth quarter

11:26 p.m.: Wilson's final pass after being chased out of the pocket is batted down, and the Raiders hang on to win 16-12.

11:24 p.m.: It's time for Hail Marys, and the first to Gipson sails out of bounds.
</item 38>

<item 39>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
“Richmond were just absolute beasts, especially their midfielders. They really worked hard all night,” Hawthorn coach Bec Goddard said after the game. “Our work
rate really dropped off and we just watched them play some really good footy. “If you’re a Hawks fan, you would’ve seen some really exciting moments of footy
tonight.

“Keep getting excited. We are coming, we’re growing, we’re getting better.” Hawthorn’s Irish ace Aine McDonagh kicked the opening goal before Tigers skipper
Katie Brennan slotted two unanswered majors to celebrate her 50th game in style. Fellow 50-gamer Greta Bodey put boot to ball to snatch her own goal before
quarter-time. A skirmish erupted in the second term after Brennan took exception to a tackle by Mattea Breed on Laura McClelland. McClelland was gifted a
50-metre penalty following a bump against Sarah Hosking by Sophie Locke and converted from inside the goal square while players were occupied by the tussle.
</item 39>

<item 40>
The story behind anguished Wallabies star's photo (Wide World Of Sports, 2023-10-07T22:10:40+00:00)
NEW PODCAST! Michael Atkinson and Sam Worthington preview a thrilling final round of pool games to decide the quarter-finalists at the Rugby World Cup in
France﻿

He wanted to regain form at club level ﻿with Urayasu D-Rocks but his hand remained up for Test selection.

"I chose to leave Australian shores and understand the ruling around that and what it holds," he said.

"I've got to perform for my club first and if you get the call up, you get the call up. If you don't, I'll take my three months break and enjoy that."

Kerevi is an unabashed Jones fan.

Eddie Jones with fans during a Wallabies training session at Stade Roger Baudras. (Getty)

"He's up at 4am working hard. We catch him in the gym, he's working hard and I swear he doesn't even sleep.
</item 40>

<item 41>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Molloy, the Swans’ star off-season recruit, turned on one of the best performances of her career to demolish their injury-hit hosts.

The former Collingwood ace was a class above as she kicked 3.4 from her 28 possessions and played a crucial role in setting up numerous other Sydney goals.
Loading “She [Molloy] was itching to get in there [in the midfield],” Swans coach Scott Gowans said. “We kept her forward deliberately. It was important Chloe
played a good block of time forward so we could have a look at it.” The Blues lost to Greater Western Sydney by two points on Saturday afternoon, denying them
the chance to leapfrog into the top eight, 8.1 (49) to 7.5 (47).

Narrm reclaim top spot Reigning premiers Narrm have reclaimed top spot on the ladder and their position as flag favourites after defeating third-placed North
Melbourne by 23 points at Ikon Park on Saturday night.
</item 41>

<item 42>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
But Livingstone said the AFL was happy with the level of competition. “Our ladder, from position five to 13 – there’s only a game separating it. It just shows
that this is a really competitive competition.”
</item 42>

<item 43>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
9:03 p.m.: Bottom of 4th — An interesting development: Max Scherzer is being pulled from the game after just 36 pitches and three scoreless innings. Scherzer
tried to take the mound for the bottom of the fourth but it appears he is being bothered by a lower back injury. It is unknown if the injury is correlated to
the comebacker he took off of his lower back in the second inning. RHP Jon Gray will get the ball.

Max Scherzer left tonight's game with back tightness pic.twitter.com/JQOP6WvlkC — FOX Sports: MLB (@MLBONFOX) October 31, 2023

8:58 p.m.: Top of 4th — Brandon Pfaadt bounces back the way Arizona needed him to. He sends Evan Carter, Mitch Garver and Jonah Heim down in order, striking out
Garver for Pfaadt's third K of the day.
</item 43>

<item 44>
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
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Dogs forward reveals battle with kidney disease Western Bulldogs forward Richelle Cranston has revealed she’s been living, and playing, with stage five chronic
kidney disease. “I still manage to do the things I love,” the inaugural AFLW player posted to Instagram. “It’s just really hard sometimes.” Richelle Cranston of
the Bulldogs: “It’s just really hard sometimes.” Credit: Getty Images The 34-year-old posted the caption along with a video detailing her life with the disease
including weekly blood tests and daily blood pressure checks, tracking water and food intake, taking medications including resonium (to lower potassium levels),
all while training in the high-performance environment.

The Dogs are Cranston’s third club after starting at Melbourne and having a stint with Geelong before heading to the Bulldogs last year. Cranston lined up for
the Bulldogs in her side’s 57-point loss to Sydney on Saturday at Whitten Oval, 14.12 (96) to 6.3 (39).
</item 46>

<item 47>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
10:26 p.m.: Bottom of 8th — Geraldo Perdomo drives in Emmanuel Rivera! The No. 8 and 9 spots in Arizona's lineup deliver as Perdomo rips an RBI single into
left. Here comes the top of the order with no outs. Rangers lead 3-1.

10:25 p.m.: Bottom of 8th — The pinch-hit decision pays off as Emmanuel Rivera drives a double down the line in right. Let's see if the Diamondbacks can finally
cash in.

10:20 p.m.: Bottom of 8th — LHP Aroldis Chapman is coming in for Josh Sborz. The Diamondbacks were going to pinch-hit LHH Pavin Smith for Evan Longoria but once
the Rangers elected to bring in Chapman, Arizona pivoted to RHH Emmanuel Rivera.

10:19 p.m.: Bottom of 8th — Adolis Garcia is leaving the game with an oblique injury.
</item 47>

<item 48>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
MORE: Inside the Cowboys historic offensive explosion vs. Giants

11. Seattle Seahawks 6-3 (13)

The Seahawks needed every ounce of their offense around Geno Smith to rally to beat the Commanders, but the get-well performance worked well for him, Kenneth
Walker and the wide receivers. The defense could be more consistent.

12. Minnesota Vikings 6-4 (14)

The new man on the Vikings, Josh Dobbs, keeps producing the same results they were enjoying offensively with Kirk Cousins, thanks to more help from the running
game for Kevin O'Connell and the defense overall under Brian Flores. Their 0-3 and 1-4 starts are distant memories as the Vikings look for a sixth straight win
in Week 11 vs. Denver.

13. Houston Texans 5-4 (16)

The Texans are looking great with C.J. Stroud leading their offense and now they've found some running game, too.
</item 48>

<item 49>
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
</item 49>

<item 50>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.16 GMT Diamondbacks 4-1 Rangers, top 8th Gurriel Jr. is up next. He bunts and I’m just getting sick of this. Pham is on second base with one out
now.



29 Oct 2023 02.15 GMT Diamondbacks 4-1 Rangers, top 8th Chris Stratton is the next Rangers reliever. He has absolutely no room for error given that there’s a
huge difference between a three-run deficit and a four-run deficit. It’s the entire basis of the archaic “save” rule! He’s here to face Pham, who puts him to
work by running up a full count on eight pitches before hitting a single to start of the top of the eighth. He’s 4-to-4 on the day.
</item 50>

<item 51>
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
</item 51>

<item 52>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
3 Twins 3, Blue Jays 1 Oct. 4 Rangers 7, Rays 1 Oct. 4 Twins 2, Blue Jays 0

Division Series

Date Result Oct. 7 TEX 3, BAL 2 (TEX, 1-0) Oct. 7 HOU 6, MIN 4 (HOU, 1-0) Oct. 8 TEX 11, BAL 8 (TEX, 2-0) Oct. 8 MIN 6, HOU 2 (Tied, 1-1) Oct. 10 HOU 9, MIN 1
(HOU, 2-1) Oct. 10 TEX 7, BAL 1 (TEX wins 3-0) Oct. 11 HOU 3, MIN 2 (HOU wins, 3-1)

Championship Series

Date Matchup Start time (ET) TV channel Result Oct.
</item 52>

<item 53>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
Jeremy Howe was collected by Charlie Cameron late in the game Credit: Getty Images

Cameron crashed into Howe as he cleared the ball from Collingwood’s defence, leaving him gasping on the ground with badly bruised ribs. The Magpies defender is
accustomed to extreme pain, having broken his arm in six places after a sickening midair collision in the opening round of the season. This pain was tolerable
by comparison, and he got up and played out the match, helping Collingwood hold on to a four-point win in one of the great grand finals. “The incident late in
the game with Charlie ... He managed to hit me relatively late, it was probably in play, [but I] got a down-field free kick,” Howe told Channel Nine on Sunday.
Jeremy Howe’s rib injury did not prevent him celebrating Collingwood’s premiership. Credit: Getty

“The ribs are incredibly sore but I think if we lost they’d be sorer. “I’ve got six months to get them right.
</item 53>

<item 54>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
At the other end, Browne racked up nine points and four assists in the opening period, which ended with scores tied at 28-28.

Vasiljevic’s third triple gave Adelaide a slender 40-39 lead, before the visitors rattled off the next 15 points and led 54-42 at half-time.

After Browne led Phoenix’s early charge, it was fellow imports Williams and Cummings who, in the second stanza, troubled the Sixers, who looked all at sea
offensively and passive defensively.

After Phoenix’s lead ballooned to 17 points midway through the third, experienced 36ers reserves Sunday Dech and Jason Cadee helped the home side briefly trim
the deficit to single digits.
</item 54>

<item 55>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
Fans of Australian rules football in the Harbour City have a reputation for being fickle. After a winless campaign in 2022, the Swans – led by ex-Collingwood
player Chloe Molloy – have been competitive this season. The team won their first AFLW match in round one and are within a game of the top eight with two rounds
to play.

But general manager of women’s football at the AFL, Nicole Livingstone, said the Swans’ off-field offering had tapped into something “uniquely Sydney” and
helped make matches more attractive.

“To go to North Sydney Oval and to have quince paste and hand-picked grapes, cheddar cheese and biscuits in a little box that’s got this beautiful wrapping on
it – they’ve really thought about what they’re doing and made it an experience,” she said.
</item 55>

<item 56>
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
</item 56>

<item 57>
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
</item 57>

<item 58>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Chris Goulding has fired off a season-high seven three-pointers to steer NBL ladder leaders Melbourne United to a 96-84 win over the Illawarra Hawks.

Operating without injured guards Ian Clark (hamstring) and Matthew Dellavedova (concussion) on Sunday, Melbourne suffered a first-half scare when Luke Travers
was forced off after a knock to his left knee.

It came as visitors Illawarra surged as much as 10 points clear during a high-scoring first half at John Cain Arena.

Facebook Twitter Whatsapp Reddit Email Share

But United captain Goulding’s hot hand kept his team in the contest as he drained 21 first-half points, including five three-pointers.

Goulding finished with 33 points including seven triples – more than any other player in a game this season – as United’s tough defence in the second half
carried them home.
</item 58>

<item 59>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
20 Phillies at Diamondbacks 8:07 p.m. TBS ARI 6, PHI 5 (Tied 2-2) Oct. 21 Phillies at Diamondbacks 8:07 p.m. TBS PHI 6, ARI 1 (PHI, 3-2) Oct. 23 Diamondbacks at
Phillies 5:07 p.m. TBS ARI 5, PHI 1 (Tied, 3-3) Oct. 24 Diamondbacks at Phillies* 8:07 p.m. TBS ARI 4, PHI 2 (ARI wins, 4-3)

*If necessary

World Series schedule

Date Matchup Start time (ET) TV channel Result Oct. 27 Diamondbacks at Rangers 8:03 p.m. Fox TEX 6, ARI 5 (TEX 1-0) Oct. 28 Diamondbacks at Rangers 8:03 p.m.
</item 59>

<item 60>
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
</item 60>

<item 61>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
3 Twins 3, Blue Jays 1 Oct. 4 Rangers 7, Rays 1 Oct. 4 Twins 2, Blue Jays 0

Division Series

Date Result Oct. 7 TEX 3, BAL 2 (TEX, 1-0) Oct. 7 HOU 6, MIN 4 (HOU, 1-0) Oct. 8 TEX 11, BAL 8 (TEX, 2-0) Oct. 8 MIN 6, HOU 2 (Tied, 1-1) Oct. 10 HOU 9, MIN 1
(HOU, 2-1) Oct. 10 TEX 7, BAL 1 (TEX wins 3-0) Oct. 11 HOU 3, MIN 2 (HOU wins, 3-1)

Championship Series

Date Matchup Start time (ET) TV channel Result Oct.
</item 61>

<item 62>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Geelong coach Daniel Lowther said the strong winds made it hard for his side to clear the ball out of their defensive 50-metre zone and to move the ball with
any certainty around the ground.

Loading “At one point the rain hit our box, it was flowing,” Lowther said. “Both teams had to fight in the conditions, but it didn’t help the game. “Our marking
contest wasn’t too flash, our ground ball representation was a bit hit and miss, so our defence were under a bit more pressure than they should have been, but
they fought back really well,” Lowther said. Collingwood next play a Sydney line-up including former Magpies star Chloe Molloy, while Geelong will take on
Richmond at Ikon Park.

Dockers spoil Saints’ finals hopes Fremantle recorded a comfortable 24-point win yesterday to bring an abrupt end to St Kilda’s four-game streak and dash their
AFLW finals hopes. J’Noemi Anderson is tackled by a group of Dockers.
</item 62>

<item 63>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
Hard to rank it any higher until we know what we’re dealing with.

Largest crowd ever for a game at Globe Life Field. #StraightUpTX pic.twitter.com/4I7NIB5eF8 — Chris Halicke (@ChrisHalicke) May 1, 2022

The old Rangers ballpark could drum up a Texas-sized atmosphere worthy of Stevie Ray Vaughan and Pat Green, but the new place — at least in the regular season —
feels very much like a multi-events space that happens to be hosting a ballgame. Maybe that changes in the playoffs? The Rangers haven’t been home since Sept.
24 when they won their last five games in Arlington, the last three of which went a long way toward keeping the Mariners out of the postseason.

With a closed roof containing all the noise, Globe Life is sure to get awfully loud, and nothing turns a glorified convention center into a real ballpark quite
like a late-inning rally in October.

No.
</item 63>

<item 64>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
He only fully focused on a potential AFL career last year after previously playing volleyball. Starred with the Calder Cannons and Victoria Metro this year
kicking 33 goals in the talent pathway. His 2km time of 6:05 at the national Draft Combine was a strong indicator of his elite endurance but also his
competitiveness for a player of his size. Is eligible to join the Western Bulldogs under the father-son rule as the son of former Bulldogs utility Matthew
Croft, who played 186 games for the club.

Weapon: Aerial ability

AFL player comparison: Max King (St Kilda)

Jordan Croft has nominated as a father-son prospect for the Western Bulldogs ????
</item 64>

<item 65>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
If the Lions had lost, they were at risk of falling out of the top four with second-season side Essendon chasing their spot. Last season’s best and fairest Ally
Anderson said her side loved playing at its training ground in Springfield, which it has made a fortress, and work well in hot conditions . “It was really hot.
It was a grind… But yeah, it was a good finish,” Anderson told Fox Footy post-game. “Every week that we play here, every time that we play here, we get better
and better. So, it was just a matter of time before we finally got the first win and then it hopefully [will] open the floodgates a bit.”

The Lions next play St Kilda before taking on the reigning premiers Melbourne in the final round. After this weekend, they have staked their claim as being
premiership contenders again. Adelaide will play top-four side North Melbourne next weekend before 18th-placed Western Bulldogs.
</item 65>

<item 66>
Best NHL prop bets tonight: Artemi Panarin, Cale Makar highlight top parlay picks for Rangers-Red Wings, Devils-Avalanche (Sporting News,
2023-11-07T22:09:00+00:00)
The winger came firing out of the gate, but the outlook has changed for the Devils in recent days after losing the superstar center Hughes to injury. Hughes
went down after slamming into the boards against the Blues, forcing New Jersey to change things on the fly. The changes have directly impacted Bratt, who was
featured on the top line alongside Hughes. With fellow center Hischier also out with an injury, leaving the Devils fairly weak down the middle and trusting
Michael McLeod to hold down the fort in between Bratt and Tyler Toffoli. As a result, Bratt has been held without an assist in each of the last two games for a
team that's missing a key contributor on offense. And it'll need him to look to score rather than play the role of playmaker. Until the Devils figure things
out, we can't trust this team to do anything positive in the offensive zone.

Win BIG with SuperDraft!
</item 66>

<item 67>
UTSA vs. Marshall odds, props, predictions: Roadrunners lay big spread in Frisco Bowl (Sporting News, 2023-12-18T22:29:26+00:00)
Pennington has thrown six interceptions and zero touchdowns on only 79 passing attempts this season.

Marshall's offense will continue to run through star RB Rasheen Ali. The senior speedster carried the offense even when Fancher was under center, totaling 1,256
yards and 15 touchdowns on the season. This offense has struggled despite Ali's efforts, ranking 93rd in scoring and 89th in yards per game.

On the season, Marshall is 4-8 ATS and 6-6 on the O/U board. The Herd won only three of their eight conference games on the season.

Marshall Thundering Herd opting out of Scooter's Coffee Frisco Bowl

While UTSA has the biggest individual loss for this game, the Herd's depth has taken a huge blow thanks to transfer portal entrants.
</item 67>

<item 68>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Arizona scored six runs over the final two innings, putting together competitive at-bats despite the dramatic deficit and forcing the Rangers to go to closer
Jose Leclerc for the final out.

Still, it wasn't nearly enough. The Diamondbacks' best hope is that their late-game surge carries over to Game 5, where they will face elimination for the third
time in this postseason.

The Rangers just need one more win to become World Series champions, and they will have the right man on the mound in Game 5 as Nathan Eovaldi makes his sixth
start of the postseason. Zac Gallen, who was less than sharp in October but earned Cy Young consideration during the regular season, will start for the
Diamondbacks with everything on the line for Arizona.

MORE: How Bruce Bochy went from retirement to World Series in one year

The Sporting News tracked live scoring updates and highlights from Game 4 of the 2023 World Series between the Rangers and Diamondbacks.
</item 68>

<item 69>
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
</item 69>

<item 70>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Magpies ruck Sabrina Frederick, who starred with 39 hit-outs and used her height to bring the ball to ground at the advantage of her midfielders, said her side
had been practising for games like this.

“Even in the chaos, it’s quite comfortable because we train it. We train what scenarios to do in what moments, and even though it’s a bit crazy, it felt so
calm. We put players in place and we know what we’re doing,” said Frederick. “But close games are good ones, for everyone. We knew they were going to come out
like that [in the last quarter]. When they’re down, they’re just going to give us everything.” Collingwood’s Brianna Davey kicks her team forward against
Geelong. Credit: Getty Frederick admitted at times she “couldn’t see” and felt like she could be “blown away”.
</item 70>

<item 71>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
32. Carolina Panthers 1-8 (31)

The Panthers found better defense and special teams to keep them in the game in Chicago, but Bryce Young still can't unlock a limited passing game and the
offensive line and running game hasn't help nearly enough.
</item 71>

<item 72>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
“The doctors may have other plans, but he’s doing alright,” Abdelfattah said. “Obviously he was out for the rest of the game and he’s in pain a little bit, but
we’ll see.”

Goulding’s golden touch too much for Breakers

Veteran shooter Chris Goulding has fired a series of clutch three-pointers to pilot NBL ladder leaders Melbourne United to a 97-88 win over New Zealand.

Goulding had a quiet first half but drove daggers into the visitors at John Cain Arena on Sunday when he found range after the main break.

In his 300th game for Melbourne, Goulding delivered his trademark when he twice launched crucial bombs to help his team edge ahead in the dying stages of a
tight contest.

Goulding’s fade-away from the corner gave United a game-high nine-point lead with three minutes left as he finished with 4-of-5 shooting from distance.
</item 72>

<item 73>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
28 Diamondbacks at Rangers 8:03 p.m. Fox ARI 9, TEX 1 (Tied 1-1) Oct. 30 Rangers at Diamondbacks 8:03 p.m. Fox -- Oct. 31 Rangers at Diamondbacks 8:03 p.m. Fox
-- Nov. 1 Rangers at Diamondbacks* 8:03 p.m. Fox -- Nov. 3 Diamondbacks at Rangers* 8:03 p.m. Fox -- Nov. 4 Diamondbacks at Rangers* 8:03 p.m. Fox --

*If necessary
</item 73>

<item 74>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 03.08 GMT The Arizona Diamondbacks win Game 2 The Arizona Diamondbacks, on the back of an impressive pitching performance by Merrill Kelly, have won
Game 2 of the 2023 World Series! The series is now tied 1-1 heading to Arizona for Monday’s Game 3.

Updated at 03.10 GMT

29 Oct 2023 03.07 GMT Diamondbacks 9-1 Rangers, FINAL Garver’s only goal here is to not make the final out of a World Series game. Luckily for him, Frías puts
him in a decent position by throwing him two straight balls to start the plate appearance. However, after two strikes, he lines out to third and, in fact, makes
the final out of a World Series game. The Arizona Diamondbacks hold on to win!
</item 74>

<item 75>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
By Chad Jennings, C. Trent Rosecrans and Stephen J. Nesbitt

In one American League Wild Card Series, the whole thing turned on a play designed around crowd noise. It was too loud at Target Field, Twins shortstop Carlos
Correa realized, for the third-base coach to warn Blue Jays baserunners about a developing pickoff play. The Twins used the noise to their advantage, picked off
Vladimir Guerrero Jr. and secured a two-game sweep.

Advertisement

In the other AL Wild Card Series, empty seats were everywhere. The Rays are an excellent team that thrives on their underdog status — low payroll, injured
players, they always find a way — but playing in front of two of the smallest postseason crowds in the past 100 years, the Rays were swept by a Rangers team
that had nine fewer wins in the regular season. The indifference was deafening.

Home-field advantage, it turns out, just isn’t the same from one ballpark to the next.
</item 75>

<item 76>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
But crowds are short of targets that could accelerate the extension of the regular season, which grows from 10 games this year to 12 games by 2025.

5,474 fans were at North Sydney Oval to watch the Swans’ first AFLW victory earlier in the season. Photograph: Jack Snape/The Guardian

The league enjoyed strong attendances in round one, which were partly attributed to the so-called Matildas effect, but some clubs have struggled to attract fans
in large numbers this season. Crowds of less than 1,500 have been recorded in both traditional markets such as Melbourne and Perth, as well as areas targeted
for growth like Blacktown and the Gold Coast.

The A-League Women launched this month with a first round highlighted by a crowd of more than 11,000 in Sydney.
</item 76>

<item 77>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 77>

<item 78>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.56 GMT Diamondbacks 9-1 Rangers, bottom 9th Saalfrank starts the bottom of the ninth, hoping to end this one as quickly as possible. Semien will
lead things off here, although one imagines the Rangers are already looking ahead to Game 3. Semien hits a booming flyball that lands foul. He takes a ball and
then fouls off the next pitch. 1-2. He then hits a ground ball that sneaks through the defenders for a single, his first hit of the game.



29 Oct 2023 02.52 GMT Two run single! (Rivera) Diamondbacks 9-1 Rangers Diamondbacks 9-1 Rangers, top 9th Rivera is up with runners on second and third but two
outs. He drives in two runs with a single to absolutely ruin my pregame prediction. He gets thrown out on second to end the inning however. To the bottom of the
ninth!
</item 78>

<item 79>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.33 GMT RBI single! (Carroll) Diamondbacks 7-1 Rangers Diamondbacks 7-1 Rangers, top 8th Carroll singles here and scores Perdomo! The Diamondbacks
are just teeing off on these relievers.



29 Oct 2023 02.31 GMT Two-run single! (Marte) Diamondbacks 6-1 Rangers Diamondbacks 6-1 Rangers, top 8th This is more like the Rangers bullpen I was expecting.
Ketel Marte is up next with the bases loaded and a chance to make the rest of this game entirely irrelevant. Pérez’s first pitch is yet another ball, this one
that barely misses the ground. 1-0. Marte takes a huge swing and the next pitch, he doesn’t make contact. However, on the next pitch, he knocks in a base hit
that’s a two-run, two-out single and the Diamondbacks have a five-run lead!
</item 79>

<item 80>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
The Kangaroos’ Alice O’Loughlin and Melbourne’s Maeve Chaplin battle for the ball. Credit: AFL Photos It was a hard-fought, low-scoring battle between the two
powerhouse sides that play a similar game style. Each set up well, are fast and like a good dose of contested marking. But Narrm controlled more of the game by
tightening around the contest and being cleaner going forward. They also defended extremely well by suffocating the opportunities North created and prevailed
5.7 (37) to 2.2 (14). While the Demons scored just one goal a quarter in the second half – Tyla Hanks in the third and Eden Zanker in the fourth – the Kangaroos
were goalless for three terms, having led by five points at the first change. Their opening goals were thanks to Niamh Martin and Tess Craven.

Then a crafty goal from Demons skipper Kate Hore to open the second term put her side up, and Melbourne never gave up the lead.
</item 80>

<item 81>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Cover 7 | Monday A daily NFL destination that provides in-depth analysis of football’s biggest stories. Each Monday, Mike Sando breaks down the six most
impactful takeaways from the week.

The San Francisco 49ers entered Week 6 riding a 15-game winning streak and looking unstoppable with a young quarterback, Brock Purdy, who was making the game
look easy. They exited with a 19-17 defeat at Cleveland, injuries to key players and, for the first time this season, a question mark or two.

Advertisement

With the previously unbeaten Philadelphia Eagles also losing ugly Sunday, this edition of the Pick Six column addresses key questions facing Super Bowl
favorites with one-third of the 18-week regular season nearly complete.

So far this season, we’ve seen the Miami Dolphins set NFL records for offense, only to lose by four touchdowns in their lone game against a true contender.
We’ve seen the Kansas City Chiefs win with defense, sometimes in spite of their offense. We’ve seen the Buffalo Bills incur devastating injuries.
</item 81>

<item 82>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
It was the Western Bulldogs’ eighth loss in a row, and their biggest-ever defeat, and they have just two rounds left to clinch a win this season. They next play
17th-placed West Coast and then top-four side North Melbourne. For the Swans, however, the victory has them challenging for a top-eight spot alongside the likes
of Gold Coast, Geelong, Collingwood, St Kilda and Carlton.

The Swans, who went winless in their debut season last year, were propelled to victory by a Chloe Molloy masterclass. After a five-goal second term, which
included a four-minute burst of three majors, Sydney had already brought up their largest score in an AFLW game by halftime. Swan Chloe Molloy celebrates a
goal. Credit: AFL Photos / Getty Images The Bulldogs held their own in the last quarter, but the damage had already been done. The total was also the biggest
the Dogs have conceded in their history, topping the 83 Melbourne kicked against them in round three.
</item 82>

<item 83>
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
</item 83>

<item 84>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Rangers 11, Diamondbacks 2

10:50 p.m. SACRIFICE FLY — Pham works a long at-bat against Stratton, and it ends in a sac-fly to trim the lead to nine.

10:44 p.m. — Now Walker delivers Arizona's third consecutive single, forcing Bradford out of the game. Chris Stratton is coming in with the bases loaded and one
out.

10:41 p.m. — Moreno follows Carroll with a single of his own. You have to give credit to the Diamondbacks' fans. They're still cheering pretty loudly.

10:40 p.m. — Corbin Carroll has struggled in this series, but he comes up with a one-out single here in the eighth.

10:34 p.m. — Semien strikes out to end the inning for the Rangers.

10:33 p.m.
</item 84>

<item 85>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
“When you’re missing a ton of shots you’ve got to win the offensive rebounding battle and they beat us on that.”

Tasmania burst out to a double-figure lead when they piled on 36 points during the opening period, and the margin blew out to 18 before halftime.

Doyle (12 points), Deng and Jack McVeigh (both 10) all did plenty of damage on the scoreboard in the first half for the visitors, who never trailed. Galloway’s
huge dunk sparked Sydney early in the third period and they cut the margin to three.

Advertisement

But he and Bolden soon exited and Crawford’s scintillating run gave the JackJumpers the upper hand. The Kings are hopeful Galloway will be fit for Saturday’s
trip to take on the Cairns Taipans.

“The doctors may have other plans, but he’s doing alright,” Abdelfattah said.
</item 85>

<item 86>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.45 GMT Diamondbacks 7-1 Rangers, top 9th Pérez is back out there to pitch, essentially in mop-up duty now. He faces Walker, who hits a single to
center. That’s Walker’s first hit of the World Series so good for him.



29 Oct 2023 02.41 GMT Diamondbacks 7-1 Rangers, bottom 8th That’s two quick outs for the Diamondbacks, so Tavares is up to try to salvage anything here for
Texas. He falls behind in the count 0-2, takes two pitches and grounds out to short. The Rangers challenge the play, but the call is confirmed. To the ninth
inning!



29 Oct 2023 02.38 GMT Diamondbacks 7-1 Rangers, bottom 8th Saalfrank gets Jung to ground out to third, sorry Jung lovers.
</item 86>

<item 87>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
Markov is “a big advocate” for all players being recognised.

“The best thing we can do is wrap our arms around them, and just let him feel what we sort of feel,” he said. “I’ve been on the other side of the fence, and it
is hard because you’re seeing all your friends succeed and sort of living the dream that you aspire to have, but I know it makes people hungrier. I know the
boys who missed out will be the ones who are training the house down, and pushing the boys who have seen the mountain top. They’re going to motivate the boys to
try and see it again.” ‘Incredibly sore’: Howe played out decider with rib injury Peter Ryan

This wasn’t the type of “car crash” injury Jeremy Howe has suffered before, but it was brutal nonetheless. The high-flying Magpie has revealed he played out the
grand final in pain after he was floored by a bone-crunching knock to the ribs from Lions forward Charlie Cameron during the last quarter.
</item 87>

<item 88>
Ground-breaking Gold Coast: Suns make AFLW finals for a second time (The Age, 2023-11-03T23:45:04+00:00)
Single filled the massive Rowbottom-size gap, collecting 25 disposals and six clearances in her prolific performance across the field while also playing a
crucial tagging role on Maddy Prespakis. Coast with the most: Georgia Clayden of the Suns celebrates after kicking a goal. Credit: AFL Photos / Getty Images The
former rugby sevens player was well-supported by Claudia Whitford (25 possessions) and Alison Drennan (22 touches). Prespakis was held to eight contested
possessions, well below a season average of 14 per game, while Georgia Nanscawen proved a potent threat with 13 contested possessions and three score
involvements.

The Bombers broke through first with a goal from Amber Clarke but young talent Darcie Davies (two goals) was able to respond after being gifted 50 metres from a
protected area infringement by Mia Bush. Daisy D’Arcy, Jacqueline Dupuy, Jamie Stanton and Davies attempted to break away from the low-scoring tug-of-war in the
second with goals of their own.
</item 88>

<item 89>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
“I can name the whole team. Everyone had their second in the last couple minutes.

“That was such a team effort, everyone had a moment there when they had to put their head over the footy and lay a tackle and not let it slip.” Swanson (25
disposals, eight clearances) stood out for the Eagles, while Bombers workhorse Maddy Prespakis (30 disposals, nine clearances) was typically prominent in the
midfield alongside Georgia Nanscawen (21, six). With two rounds left, West Coast have a chance to build their winning streak when they meet the bottom of the
table Western Bulldogs next round. Slipping one place to sixth, Essendon have must-win matches against Carlton and Gold Coast on the road to the finals. The
Bombers will be without Steph Cain, who was sidelined with a concussion after an elbow to the head from Swanson.
</item 89>

<item 90>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Check out all of the key moments you might have missed.

World Series Game 4 final score

1 2 3 4 5 6 7 8 9 F Rangers 0 5 5 0 0 0 0 1 0 11 Diamondbacks 0 0 0 1 0 0 0 4 2 7

World Series results. highlights from Rangers vs. Diamondbacks Game 4

(All times Eastern)

Final: Rangers 11, Diamondbacks 7

11:24 p.m. — Walker pops out in foul territory, and the Rangers ride an offensive explosion way back in the early innings to a Game 4 win. Texas is one win away
from its first championship. The Rangers can win it all as early as tomorrow night at Chase Field.
</item 90>

<item 91>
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
</item 91>

<item 92>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
A very clean ball handler with a dazzling burst of speed, he was a consistent performer across all four matches for the Allies, averaging 16.5 disposals at 80
percent efficiency. His speed and power really shone through at the national Draft Combine where he was ranked second in the 20m sprint (2.92 seconds) and
standing vertical jump (78cm) as well as being third in the running vertical jump (95cm) which confirmed his elite athletic profile.

Weapon: Speed and ball use

AFL player comparison: Dan Houston (Port Adelaide)

Will Green

State: Victoria Metro

State League Club: Northern Knights

Community Club: Northcote

Date of Birth: 08/09/05

Height: 204cm

Developing tall who impressed throughout the year with his ruck craft, marking and mobility when playing for the Northern Knights, Victoria Metro and the
Australia under-18 team.
</item 92>

<item 93>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
AAP Pies hold on against comeback Cats

Sunday’s clash between Collingwood and Geelong at Victoria Park was less about who was the overall better side than it was decided by who could adapt best to
the blustery wind and rain. The answer: the Magpies. Collingwood survived a fourth quarter comeback from Geelong to finish with a six-point victory and stay
firmly in finals contention, whereas the Cats now face an uphill battle to finish in the eight in two weeks’ time. Jordyn Allen of the Magpies is tackled by
Geelong’s Claudia Gunjaca in the round-eight match at Victoria Park. Credit: Getty Geelong scored just one point in the first quarter and had just 1.3 on the
board at three-quarter-time, but kicked two goals to none in the final term to close in on Collingwood.
</item 93>

<item 94>
Ground-breaking Gold Coast: Suns make AFLW finals for a second time (The Age, 2023-11-03T23:45:04+00:00)
With only 0.4 of a percentage point separating Sydney in ninth and St Kilda in eighth, the win assured the Swans of retaking eighth spot. If the Saints had
qualified, it would have been their maiden finals appearance. Saints goalkicker Jesse Wardlaw had a heavy collision with Carlton’s Keeley Sherar late in the
final quarter of their clash.

Georgia Patrikios showed her class in the do-or-die match, collecting 25 disposals and eight contested possessions in a powerhouse display, while Hannah Priest
was a brick wall in defence, with nine intercept possessions. Abbie McKay worked overtime to counter Patrikios in the midfield, but her side was outclassed
across the park. McKay racked up 28 disposals and 12 clearances alongside Mimi Hill (30 disposals), while defender Sherar (17) toiled against a potent Saints
attack. Meanwhile, Sydney prevailed in a fierce tug-of-war with the Dockers to seal their first AFLW finals appearance.
</item 94>

<item 95>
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
</item 95>

<item 96>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
10:35 p.m.: Top of 9th — The Diamondbacks are sticking with Luis Frias, but he walked Evan Carter to start the inning.

Eighth inning: Rangers 3, Diamondbacks 1

10:31 p.m.: Bottom of 8th — And Aroldis Chapman escapes trouble! Corey Seager makes a great backhand play on a grounder from Ketel Marte, setting up a 6-4-3
double play to end the inning. The Rangers remain in the lead 3-1.

WOW. 🤯



What a double play to get out of the inning!!



📺: FOX pic.twitter.com/zslK4k9L6X — FOX Sports: MLB (@MLBONFOX) October 31, 2023

10:30 p.m.: Bottom of 8th — Aroldis Chapman gets Corbin Carroll to strike out looking, freezing the star rookie on a filthy slider.
</item 96>

<item 97>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
Second inning: Rangers 0, Diamondbacks 0

8:30 p.m.: Bottom of 2nd — Lourdes Gurriel Jr. popped out to second, bringing Alek Thomas to the plate with two outs. Thomas ripped a line drive back at Max
Scherzer, which ricocheted perfectly to 3B Josh Jung who made a laser throw to first to get Thomas out in time. What a bizarre inning.

8:27 p.m.: Bottom of 2nd — Adolis Garcia on the defensive end! Tommy Pham singled to right field and Christian Walker tried to score from second, but Garcia —
who has one of the best outfield arms in baseball — hosed him at home plate to save a run. Pham advanced to second on the throw.

Christian Walker is thrown out by Adolis Garcia after blowing through the stop sign! 😮🛑
</item 97>

<item 98>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Ex-Taipan Kouat Noi (18 points) top-scored for the visitors, while Jaylen Adams (13) and DJ Hogg (13) – playing against his former side in his long-awaited
debut for his new team following a shoulder injury – got on the scoresheet, but both shot under 30 per cent, embodying the Kings’ rocky evening.

The two-time reigning champions were all at sea early, out-rebounded 18-6 in the opening term while missing their first 15 three-pointers.

Cairns boosted their 26-20 quarter-time buffer to 12 points shortly before Miller’s night ended in stomach-churning style.

Advertisement

The injury left their backcourt stocks further depleted, with Taran Armstrong (foot) and captain Tahjere McCall (family reasons) already missing.
</item 98>

<item 99>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
9:44 p.m. — Make it 6-for-6 for Nelson, who has coasted through two scoreless innings. Let's see if Arizona can put any pressure at all on the Rangers.

9:43 p.m. — Nelson gets the first two outs without incident. He's retired all five batters he's faced.

9:40 p.m. — Fan on the field! At least there's some action.

9:37 p.m. — Heaney retires Alek Thomas, so the Diamondbacks come away from that opportunity with only one run. They're going to need more.

Rangers 10, Diamondbacks 1

9:35 p.m. SACRIFICE FLY — Gurriel hits one a long way to right field, but it's caught near the warning track. Still, it's a run. Moreno scores to put Arizona on
the board.

9:33 p.m.
</item 99>

<item 100>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
They finished with a staggering 23.

The Breakers were left to rue wayward free-throw shooting (12 from 20 attempts), which meant they were never able to open up a double-digit lead.

Former Golden State Warriors forward Anthony Lamb (25 points) is acclimatising quickly to the NBL, though the Breakers recruit had too little help as he notched
nine fourth-quarter points.

Advertisement

© AAP
</item 100>

<item 101>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
The 49ers spent an offseason chirping at the Birds – Samuel called one Eagles cornerback “trash” – and then entered the Linc as a rare betting favorite against
a 10-win team at home.

The Eagles (10-2) suffered a scare when Hurts jogged off the field in the fourth and went straight to the locker room. He was cleared to play and returned to
action with about 10 minutes left. It was not immediately clear when Hurts was injured.

By the time last season’s NFL MVP runner-up returned, the Eagles trailed 35-13 and were on their way toward their first home loss of the season. Hurts did hit
DeVonta Smith for a two-yard TD on his return drive. He finished 26-of-45 passing for 298 yards. Purdy put the finishing touches on the win with a 46-yard TD to
Samuel.

Perhaps all that braggadocio paid off for the 49ers.
</item 101>

<item 102>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.37 GMT Diamondbacks 7-1 Rangers, bottom 8th Andrew Saalfrank is pitching now for Arizona as Kelly gets a well-earned rest. Rivera stays in the
game, playing third base. Lowe is at the plate for the Rangers and he promptly grounds out to second.



29 Oct 2023 02.36 GMT Me earlier: “I’m going to guess this ends with a score like Diamondbacks 6-2 Rangers.” If this holds up, I want to claim partial credit.



29 Oct 2023 02.34 GMT Diamondbacks 7-1 Rangers, top 8th Moreno strikes out on three pitches to finally end the inning, but the damage is done and this one feels
all but out of reach for Texas. Still, the game must go on and we head to the bottom of the 8th inning.
</item 102>

<item 103>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
the Patriots. At least Jonathan Taylor is doing his normal things and the defense is playing well again while Gardner Minshew looks meh.

18. Los Angeles Chargers 4-5 (17)

The Chargers got well offensively with Justin Herbert, Keenan Allen and Austin Ekeler against the Lions. But the defense went back to crumbling vs. big pass
plays and added wilting against the run. The pressure is right back on Brandon Staley with a trip to Green Bay next.

20. Tampa Bay Buccaneers 4-5 (23)

Baker Mayfield and the offense is back on track to move the ball well after a brief midseason slump. They're still not lighting it up, but the Bucs are back to
playing smart complementary football with their defense rebounding and still might have found a long-term QB answer.

21.
</item 103>

<item 104>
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
</item 104>

<item 105>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
— Semien strikes out to end the inning for the Rangers.

10:33 p.m. — The game was briefly paused while the public address announcer asked fans to stop throwing paper airplanes onto the field. That's where this game
is right now.

Rangers 11, Diamondbacks 1

10:29 p.m. HOME RUN — For the first time since the third inning, the Rangers have a run. Jonah Heim blasts a home run to right field to extend Texas' lead back
to 10.

The Heim Hammer 💥



📺: FOX pic.twitter.com/G4pO4pz9jv — FOX Sports: MLB (@MLBONFOX) November 1, 2023

10:24 p.m. — Jankowski collides with Semien in foul territory but makes a nice catch for the final out of a quick inning for Bradford.

10:20 p.m. — Cody Bradford is into the game to pitch for Texas.
</item 105>

<item 106>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.58 GMT Diamondbacks 9-1 Rangers, bottom 9th Luis Frías is coming into the game to get the final two outs for Arizona, possibly against Rangers
pinch-hitter Robbie Grossman. Stay tuned.

Updated at 03.00 GMT

29 Oct 2023 02.57 GMT Diamondbacks 9-1 Rangers, bottom 9th Seager is up next. He hits a long flyball that’s caught in centerfield. The Rangers are down to their
last two outs of Game 2.
</item 106>

<item 107>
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
</item 107>

<item 108>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
“Tackled above waist and below shoulders. No sling or double motion. Sheppard lands on her back. ′ ‘Girls’ play hard too,” Harford said on X, the social media
site formerly known as Twitter. This echoed Collingwood defender and Fox Footy commentator Ruby Schleicher’s thoughts at the time, who called it a “monster
tackle” but believed it was “fair”. “I don’t see any dirtiness in that,” Schleicher said on Fox Footy. “It was pretty heavy on her head, wasn’t it? I look at
that – I still see a fair tackle. There’s no doubt the match review [officer] will look at it because they have to I guess. The duty of care for the player.”

The decision a week comes after Adelaide premiership defender Najwa Allen was handed a three-ban suspension, the longest ban in AFLW history, for a high bump on
Western Bulldog Kirsten McLeod. The Crows elected not to challenge the decision.
</item 108>

<item 109>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Advertisement

But when the Washington Wizards waived him just before pre-season training camp, the 26-year-old decided to return to the NBL – signing with the Sixers on
Tuesday, which didn’t please Sydney’s powerbrokers.

“We originally amended the contract in good faith and completed our roster with the understanding that ‘DJ’ (Vasiljevic) would play internationally this
season,” Kings chief executive Chris Pongrass said.

“We are disappointed with how this has been handled and another NBL team’s role in this process.”

Australian basketball legend and Kings co-owner Andrew Bogut chimed in on X where he posted, in part, that Sydney had granted Vasiljevic a release “after he
told us he wanted to ‘chase his NBA dream’, not his NBL dream with another club”.
</item 109>

<item 110>
ASX set to drop as Wall Street’s September slump deepens (The Sydney Morning Herald, 2023-09-26T19:11:30+00:00)
ETF provider Betashares, which manages $30 billion in funds, reached an agreement to acquire Bendigo and Adelaide Bank’s superannuation business, in its first
venture into the superannuation sector. Betashares said it was part of a longer-term strategy to expand the business into the broader financial sector. Shares
in Bendigo increased 0.6 per cent on the news. REITS (up 0.4 per cent) was the strongest sector on the index as Goodman added 0.5 per cent and Dexus climbed 2.8
per cent. The laggards Casino operator Star Entertainment Group’s shares hit an all-time low of 60¢ after it raised $565 million. They closed the session 16 per
cent weaker at 63¢. Star, which raised $800 million in February, has had to return to the market for fresh funding and is hoping to raise $750 million at a
share price of 60¢ a share.
</item 110>

<item 111>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Week 10 in the NFL had some of the league's best teams not playing. But that didn't stop the excitement, with five teams winning on walk-off field goals and
more games coming right down to the wire.

With that, there were some surprising results and expected domination. Some favorites dug deep to win. Some underdogs turned in shocking upsets.

Putting the latest wins and losses into a blender, here's Sporting News' updated look at how all teams stack up against each other, 1-32 going into Week 11:

NFL WEEK 11 PICKS: Straight up | Against the spread

NFL power rankings Week 11

1. Philadelphia Eagles 8-1 (previous week: 1)

The Eagles enjoyed a bye trying to get a little healthier for the more difficult stretch run in a top-heavy NFC as they have tough games at the Chiefs (the
Super Bowl 57 rematch), vs. the Bills, vs.
</item 111>

<item 112>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
The Crows elected not to challenge the decision. ‘Horror week’: Bombers stunned by struggling, controversy-hit Eagles West Coast withstood a late-term surge
from Essendon to narrowly claim their second win of the AFLW season.

Fresh off a controversy caused by comments their coach Michael Prior made following last week’s 70-point loss to Melbourne, the Eagles prevailed 3.5 (23) to 2.7
(19) in a slugfest at the appropriately named Windy Hill on Sunday. West Coast’s Kate Bartlett (left) and Isabella Lewis celebrate Sunday’s surprise win over
Essendon flanked by their teammates. Credit: Getty Prior had blasted the decision to pit strugglers West Coast against defending premiers Melbourne, saying:
“How we play that team is beyond me. That is what you get when you get fixturing like that.” He later backtracked on the criticism, but his comments did put
added pressure and focus on his team this week. Michael Prior guided West Coast to a gutsy win.
</item 112>

<item 113>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Stepping up were acting skipper Bul Kuol (24, played all 40 minutes) and big Sam Waardenburg (22) for the Snakes, who shrugged off last Thursday’s
buzzer-beating heartbreak in Illawarra by taking the NBL’s most prized scalp.

Advertisement

It shot them from fifth to third on the ladder, while sending the Kings slumping from second to fourth.

“We kept moving down the bench to bring guys in,” Cairns coach Adam Forde said. “Everyone responded.

“I’m super happy for the group that they could fill some short-term reward with a win at home.”
</item 113>

<item 114>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
ET.

How to watch the 2023 World Series

Channel: Fox (U.S.) | Sportsnet (Canada)

Fox (U.S.) | Sportsnet (Canada) Live stream: Fox Sports app, Fubo (U.S.) | Sportsnet NOW (Canada)

Fox will carry the full World Series between the Rangers and Diamondbacks. Joe Davis will be handling play-by-play, while John Smoltz will provide commentary.
Ken Rosenthal and Tom Verducci will be reporting from the dugouts.

For those who have cut the cord on cable, fans can find the game on the Fox Sports app or with Fubo, which offers a free trial. Canadian viewers can find the
game on Sportsnet or on Sportsnet NOW.

MLB playoff schedule, results

(All times Eastern)

American League

Wild Card

Date Result Oct. 3 Rangers 4, Rays 0 Oct. 3 Twins 3, Blue Jays 1 Oct.
</item 114>

<item 115>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Their playoff hopes look much better after their stunning comeback vs. the Ravens.

9. Jacksonville Jaguars 6-3 (4)

The Jaguars got an NFC wake-up call against the 49ers, who were much more prepared after a Week 9 bye than they were. Jacksonville needs to forget that debacle
and get back on track, stat. The team gets a division double vs. Tennessee and Houston before facing Cincinnati.

10. Dallas Cowboys 6-3 (11)

The Cowboys took advantage of their "no contest" vs. the Giants at home with Dak Prescott continuing to ball as a passer and runner. They need to keep the
defense and running game success, too, in bigger games going forward.

MORE: Inside the Cowboys historic offensive explosion vs. Giants

11.
</item 115>

<item 116>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Their defense should be getting a little better to support their often explosive offense. They should feel good about a Week 11 rebound vs. the Raiders.

7. Pittsburgh Steelers 6-3 (9)

The Steelers are playing the way Mike Tomlin wants, with the running game rolling to big totals with Jaylen Warren and Najee Harris and the defense doing what
it needs, more so vs. pass than run, in key moments. You can't argue with the overachieving results.

8. Cleveland Browns 6-3 (10)

The Browns proved they can win games with defense in another way, with big plays. They also have more offensive pop when Deshaun Watson plays well and the
running game doesn't slump. Their playoff hopes look much better after their stunning comeback vs. the Ravens.

9.
</item 116>

<item 117>
Ground-breaking Gold Coast: Suns make AFLW finals for a second time (The Age, 2023-11-03T23:45:04+00:00)
“But I go out with on a happy note. I love these girls and I’ll be over at the pancake pocket [Pancake Parlour at Whitten Oval] watching them from now on and
have a few bevs on the sideline.” Roos’ lock in top-four spot; Dogs have issues to work through in off-season North Melbourne secured third spot on the ladder
and the double chance in finals after downing the Western Bulldogs by a whopping 46 points. They will head into finals with momentum but a glaring issue to work
on: kicking accuracy. Despite the comfortable win, they could have done a lot more damage after booting double the number of behinds to goals.

Star midfielder Ash Riddell, who had 36 touches and seven clearances, said she was excited to go up against Melbourne or Adelaide in the first weekend of finals
depending on other results this round, as they were the only two sides who beat them this year.
</item 117>

<item 118>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
9:42 p.m.: Top of 6th — Evan Carter punched a single to left but Miguel Castro worked his way out of a jam. Mitch Garver flew out to center and Jonah Heim
grounded out to third, where Evan Longoria made a nice play and throw to get the runner in time.

9:35 p.m.: Top of 6th — Corey Seager flew out to center to start the inning but Brandon Pfaadt's night will be over after he issued a free pass to Adolis
Garcia. Torey Lovullo will go to RHP Miguel Castro with Evan Carter coming to the plate.

Pfaadt finished with four strikeouts and three earned runs on four hits and two walks over 5.1 innings.

Fifth inning: Rangers 3, Diamondbacks 0

9:28 p.m.: Bottom of 5th — Jon Gray is cruising.
</item 118>

<item 119>
The story behind anguished Wallabies star's photo (Wide World Of Sports, 2023-10-07T22:10:40+00:00)
"Last week 45,000 fans (versus Portugal), last night (60,000 in Lyon). Rugby's such a small aspect in terms of Australians but our fans have turned up here,
we've seen them and spoken to them and their unconditional love for us, the fact that they came 20,000km to get here and support us, has been awesome.

"My message is just to understand that we're working extremely hard, there's no stone unturned, especially the youth in this team, to leave the jersey in a
better place and just to stick with us.

"I know the results haven't been coming our way the last couple of years but when it does turn, that's what we're building towards.﻿"
</item 119>

<item 120>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
15 Rangers at Astros 8:15 p.m. Fox TEX 2, HOU 0 (TEX, 1-0) Oct. 16 Rangers at Astros 4:37 p.m. Fox or F TEX 5, HOU 4 (TEX, 2-0) Oct. 18 Astros at Rangers 8:03
p.m. FS1 HOU 8, TEX 5 (TEX, 2-1) Oct. 19 Astros at Rangers 8:03 p.m. FS1 HOU 10, TEX 3 (TIE, 2-2) Oct. 20 Astros at Rangers* 7:07 p.m. FS1 HOU 5, TEX 4 (HOU,
3-2) Oct. 22 Rangers at Astros* 8:03 p.m. FS1 TEX 9, HOU 2 (TIED, 3-3) Oct.
</item 120>

<item 121>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 03.04 GMT Diamondbacks 9-1 Rangers, bottom 9th Frías can end the game right here, as long as he can get García out. He falls behind 2-1, which would
be worrisome if he wasn’t working with an eight-run lead. Semien takes second on defensive indifference but he would have made it there anyways because García
eventually takes ball four. There’s runners on first and second but the key stat remains the fact that there’s two outs in the ninth inning.



29 Oct 2023 03.01 GMT Diamondbacks 9-1 Rangers, bottom 9th Grossman looks at a Frías ball to start his at-bat but three strikes later, he’s out of there. The
Rangers are down to their final out.
</item 121>

<item 122>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
Nathaniel Lowe took him deep to the warning track but Lourdes Gurriel Jr. was there to track it down. Josh Jung grounded out to short and Leody Tavares grounded
out to third.

9:53 p.m.: Top of 7th — LHP Kyle Nelson will enter the game for Miguel Castro with a couple of lefties, Nathaniel Lowe and Josh Jung, coming to the plate to
start the inning.

Sixth inning: Rangers 3, Diamondbacks 0

9:49 p.m.: Bottom of 6th — The Diamondbacks picked up just their third hit of the game on a two-out Ketel Marte single on a line drive off of Marcus Semien's
glove, but they failed to make any noise. Geraldo Perdomo and Corbin Carroll both struck out, and Gabriel Moreno flew out to right to end the inning.

9:42 p.m.
</item 122>

<item 123>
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
</item 123>

<item 124>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
They also seemed invigorated for Jonathan Gannon on defense and special teams. Look for the Cardinals to finish strong and play a whole lot of spoiler.

30. New England Patriots 2-8 (28)

The Patriots tried to win a game by hiding Mac Jones and their quarterbacks in general. They almost pulled it off with the running game dominating and
short-handed defense making a lot of plays, but they didn't see the results in Germany ahead of a tough bye for Bill Belichick.

31. New York Giants 2-8 (30)

The Giants can just flush away this season without Daniel Jones and Tyrod Taylor. The injuries go to their offense early and remained relentless, and now their
defense is falling apart, too. The question is, will Brian Daboll get a massive mulligan after his rookie playoff leadership?

32.
</item 124>

<item 125>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
The Rangers can win it all as early as tomorrow night at Chase Field.

The @Rangers are one win away from their first #WorldSeries title in franchise history 🤠 pic.twitter.com/cHb2I3ZBOS — FOX Sports: MLB (@MLBONFOX) November 1,
2023

Rangers 11, Diamondbacks 7

11:22 p.m. 2-RUN SINGLE — The Snakes are still alive. Gabriel Moreno singles in two more runs to trim the Rangers' lead to 11-7.

The Snakes are not going away quietly 👀



📺: FOX pic.twitter.com/4XtYSF0fZj — FOX Sports: MLB (@MLBONFOX) November 1, 2023

11:18 p.m. — Bochy is bringing in Jose Leclerc for the final out despite the six-run lead...

11:17 p.m.
</item 125>

<item 126>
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
</item 126>

<item 127>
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
</item 127>

<item 128>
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
</item 128>

<item 129>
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
</item 129>

<item 130>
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
</item 130>

<item 131>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
Hanks was pivotal for the Demons and starred with 26 disposals, seven tackles and one goal, while her partner in the midfield Olivia Purcell had 28 touches,
five clearances and five tackles. For the Roos, Ash Riddell led the disposal count with 31, while skipper Emma Kearney was crucial in defence. Melbourne’s
Alyssa Bannan is tackled by Lulu Pullar of the Kangaroos. Credit: Getty Hanks said with the state of competition, they just had to take it week by week, but it
was good to get the win. “We knew we were up against the best tonight,” said Hanks. “It’s a nice feeling tonight.”

Lions roar in big battle Meanwhile, on Saturday afternoon, the Brisbane Lions put an end to Adelaide’s unbeaten run with a three-point victory at Brighton Homes
Arena in a top-four thriller, 5.12 (42) to 6.3 (39), in a spectacle worthy of being a final.
</item 131>

<item 132>
ASX to rise after interest rate hopes boost US shares (The Sydney Morning Herald, 2023-11-05T20:56:22+00:00)
The laggards On the losing end, energy companies (down one per cent) weighed down the index. Woodside (down 0.8 per cent), Santos (down 0.4 per cent) and Ampol
(down 1.2 per cent) dropped, along with coal miners Yancoal (down 1.7 per cent) and Whitehaven (down 2 per cent). Lynas Rare Earths (down 3.1 per cent) was the
biggest large-cap decliner, while industrials companies (down 0.2 per cent) including Computershare (down 2.9 per cent), Seven West Holdings (down 1.9 per cent)
and Worley (down 1.3 per cent) were also weaker. The lowdown

TMS Capital portfolio manager Ben Clark said the big news for markets on Monday was the trading update from Westpac, which he said led a resurgence in the
banking sector’s performance.
</item 132>

<item 133>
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
</item 133>

<item 134>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
Ninth inning: Rangers 3, Diamondbacks 1

10:56 p.m.: Bottom of 9th — And José Leclerc strikes out both Christian Walker and Tommy Pham swinging to end the game! Rangers win! That's nine straight road
victories for Texas.

José Leclerc seals the W in Game 3 of the #WorldSeries for the @Rangers! 👏



📺: FOX pic.twitter.com/mvGRsBnLh3 — FOX Sports: MLB (@MLBONFOX) October 31, 2023

10:51 p.m.: Bottom of 9th — Gabriel Moreno thought he had a lead-off walk but the home plate umpire saw it as a strike even though it was off the plate. Moreno
grounded out to third on the next pitch. A tough break for the Diamondbacks.

10:49 p.m.
</item 134>

<item 135>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Weapon: Intercept marking

AFL player comparison: Will Day (Hawthorn)

Advertisement

James Leake

State: Tasmania

State League Club: Tasmania Devils

Community Club: Launceston

Date of Birth: 02/10/05

Height: 187cm

Medium defender and forward who won All Australian honours as a defender for the Allies at the National Championships in the middle of the season then played
some eye-catching matches as a forward for the Tasmania Devils in the Coates Talent League during a breakout season. With mercurial ability in the air and
uncanny ability around goals he looks to have unique versatility which was on display during 11 matches for the Devils where averaged 16.1 disposals and kicked
17 goals, which included a five-goal haul against the Dandenong Stingrays in Round 17.
</item 135>

<item 136>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
But the Hawks belted down the court and the ball found itself in Harvey’s hands for their final roll of the dice.

His deep three swished through the net with one second remaining, sending the home crowd into raptures and improving the Hawks to 2-4.

“I turned around to my assistants and I said, ‘That’s why we have him (Harvey)’,” said Hawks coach Jacob Jackomas.

“It’s good that people can be reminded how special he is at the end of the clock.

“In that space, he always gives us a chance.”

The Taipans are now 2-2 to start the season, having also dropped their two games against NBA sides as part of that league’s pre-season.

Advertisement

“It’s a tall order to expect us to win if we keep giving up second-chance points,” said Taipans coach Adam Forde.
</item 136>

<item 137>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Also showed he can go forward and have an impact during his time with the Murray Bushrangers.

Weapon: Rebound ability and athleticism

AFL player comparison: Sam Taylor (GWS Giants)

Ethan Read

State: Queensland

State League Club: Gold Coast Suns Academy

Community Club: Palm Beach Currumbin

Date of Birth 07/07/05

Height: 202cm

Mobile and skillful ruckman whose work rate and ball use are outstanding features of his game, along with his aggressive work at stoppages. A member of the Gold
Coast Suns Academy, he was a dominant force for the Allies at the National Championships and earned All Australian honours. Had a massive impact on all four
games, averaging 21.5 disposals at 76 percent efficiency, 7.5 marks and 13 hitouts to play an important role in the Allies’ first title win.
</item 137>

<item 138>
Ground-breaking Gold Coast: Suns make AFLW finals for a second time (The Age, 2023-11-03T23:45:04+00:00)
Melbourne’s Lauren Peace fights for the ball againt the Lions. Credit: Getty Images The Lions were at risk of slipping from the top four after last week’s
21-point loss to St Kilda, but will now finish the home-and-away season fourth, avoiding a sudden-death elimination final and marking coach Craig Starcevich’s
75th game in style.

Meanwhile, Melbourne ceded the minor premiership to Adelaide and dropped to second spot. The Lions put on a show across the park, with powerhouse duo Ally
Anderson (22 disposals) and Jade Ellenger (22) going to work in the midfield while Dakota Davidson (two goals) led the charge in the forward line. Captain Bre
Koenen was superb in defence as she played on Melbourne’s leader Kate Hore, collecting a game-high 12 intercept possessions and limiting the prolific goalkicker
to just one goal. Lions duo Charlotte Mullins and Ruby Svarc celebrate.
</item 138>

<item 139>
No. 17 Arizona dominates No. 22 Utah, 42-18 (Rivals, 2023-11-18T23:45:32+00:00)
"Great win for the program," Arizona head coach Jedd Fisch said following the win. "Great win for our team, great win for our seniors, great win for Tucson,
appreciate Tucson coming out in full force, selling out the stadium. ... I think you might as well put the season tickets on sale for next year on Monday and
see if we can get six sell outs."

Leading the Wildcats was junior safety Dalton Johnson, logging 11 tackles as well as two tackles for loss in the UA’s routing.

"Dalton is a fantastic tackler," Fisch said. "When he's around the ball, he gets them down."

After failing continuously on trick plays involving receiver Tetairoa McMillan passing behind the scrimmage this season, Arizona head coach Jedd Fisch designed
it again — this time to perfection — with McMillan finding a wide-open fifth-year senior Michael Wiley to score a touchdown in his last game in Tucson.
</item 139>

<item 140>
The story behind anguished Wallabies star's photo (Wide World Of Sports, 2023-10-07T22:10:40+00:00)
But I don't think people really understand demons, everyone's fights in between.

"Eddie's a human as well and at the end of the day it's a results-driven sport, you know, we need results to get that. But he's committed to us and we love that
about him.

"He hasn't thought about going home, he's thought about how we can contribute best and that's what we've done these last three days. I feel for him, you know,
like as a head coach, you maybe can't show that side of himself.

Eddie Jones and Will Skelton talk at Stade Roger Baudras. (Getty)

"But he's been so strong for us and gives us strength to just be positive. And again, we put ourselves in this situation."

Wide World of Sports also asked Kerevi to deliver a message to disillusioned Wallabies fans.﻿

"I think at home there's so many sports going on and some saying rugby's dying, but rugby's massive here overseas," he said.
</item 140>

<item 141>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
: Bottom of 5th — Jon Gray is cruising. Despite an impromptu appearance, the Rangers pitcher has sent down the first six batters he has faced. Lourdes Gurriel
Jr. and Alek Thomas both grounded out and Evan Longoria popped out to first in foul play.

9:19 p.m.: Top of 5th — Brandon Pfaadt survives a lead-off walk to Nathaniel Lowe unscathed. He struck out Josh Jung, then Leody Tavares lined out to third and
Marcus Semien grounded out to third to end the inning.

Fourth inning: Rangers 3, Diamondbacks 0

9:07 p.m.: Bottom of 4th — Jon Gray didn't need much time to settle in. He struck out Gabriel Moreno, Christian Walker grounded out to third and Tommy Pham flew
out to center for an easy 1-2-3 inning.

9:03 p.m.
</item 141>

<item 142>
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
</item 142>

<item 143>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
Third inning: Rangers 3, Diamondbacks 0

8:51 p.m.: Bottom of 3rd — Max Scherzer assures the Diamondbacks don't answer right away, getting through the bottom of the 3rd with little resistance. He
struck out Evan Longoria and got Geraldo Perdomo to fly out to right before issuing a two-out walk to Corbin Carroll. Carroll advanced to second on a wild
pitch, but Scherzer got Ketel Marte to fly out to left to end the frame.

8:45 p.m.: Top of 3rd — Brandon Pfaadt got Adolis Garcia to strike out swinging to end the inning. The damage was limited to three runs.

8:43 p.m.: Top of 3rd — Corey Seager rips a two-run home run!
</item 143>

<item 144>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
28 Diamondbacks at Rangers 8:03 p.m. Fox ARI 9, TEX 1 (Tied 1-1) Oct. 30 Rangers at Diamondbacks 8:03 p.m. Fox TEX 3, ARI 1 (TEX, 2-1) Oct. 31 Rangers at
Diamondbacks 8:03 p.m. Fox -- Nov. 1 Rangers at Diamondbacks* 8:03 p.m. Fox -- Nov. 3 Diamondbacks at Rangers* 8:03 p.m. Fox -- Nov. 4 Diamondbacks at Rangers*
8:03 p.m. Fox --

*If necessary
</item 144>

<item 145>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Weapon: Versatility and contested ball-winning ability

AFL player comparison: Callum Mills (Sydney Swans)

"All through my junior football, my dad placed a big emphasis on playing every position. I think that came to the fore this year a little bit."



Tassie’s 'Mr Fix-It' James Leake is shaping as a first-round pick following an impressive season.https://t.co/fwnC96Uzdw — AFL (@AFL) November 3, 2023

Kane McAuliffe

State: South Australia

State League Club: North Adelaide

Community Club: Central Augusta

Date of Birth: 01/03/05

Height: 187cm

A powerful midfielder who wins his own ball and is a penetrating left-foot kick. Is a strong and aggressive tackler as well as being an accomplished extractor
of the ball from stoppages using his clean hands and vision to set up the play.
</item 145>

<item 146>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
23 Rangers at Astros* 8:03 p.m. Fox or FS1 TEX 11, HOU 4 (TEX wins, 4-3)

*If necessary

National League

Wild card series

Date Result Oct. 3 Diamondbacks 6, Brewers 3 Oct. 3 Phillies 3, Marlins 1 Oct. 4 Diamondbacks 5, Brewers 2 Oct. 4 Phillies 7, Marlins 1

Division Series

Date Result Oct. 7 PHI 3, ATL 0 (PHI, 1-0) Oct. 7 ARI 11, LAD 2 (ARI, 1-0) Oct. 9 ATL 5, PHI 4 (Tied 1-1) Oct. 9 ARI 4, LAD 2 (ARI, 2-0) Oct. 11 PHI 10, ATL 2
(PHI, 2-1) Oct.
</item 146>

<item 147>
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
</item 147>

<item 148>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Uses his dazzling speed to break the lines and kicks the ball with pinpoint accuracy on his preferred left foot. Averaged 32.8 disposals and 5.8 clearances
across four matches for the Allies at the National Championships to earn All Australian honours. Was equally dominant for the Tasmania Devils in the Coates
Talent League having more than 30 disposals in seven of his nine matches and also kicked 12 goals. Showed he could match it against more experienced opponents
by having 20 disposals and three clearances in Australia’s win over Carlton’s VFL team.
</item 148>

<item 149>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
It’s not that we don’t think Arizona can beat L.A. at home — the Diamondbacks split six games against the Dodgers at Chase Field this season — but it’s less
than a seven-hour drive from Dodger Stadium to downtown Phoenix, and we’re concerned that all the quirks of that ballpark could be rendered meaningless if
there’s a bunch of Dodgers blue in the crowd.

Advertisement

There’s a lot to like. The pool. The retractable roof. We love it. We hope you prove us wrong. Show up, go nuts, and leave a comment — click to subscribe! —
telling us we don’t know a rattlesnake from a water moccasin. We deserve it.

But if we had to go on the road for a playoff game, at least in this round, we’d choose your ballpark. Consider it a compliment! Or maybe we just like the dry
heat.

No. 7: Texas Rangers Team Venue Opened Capacity Att.
</item 149>

<item 150>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
Thanks to everybody who followed along with us tonight. Ciao!



29 Oct 2023 03.12 GMT Merrill Kelly Despite the final score, this was a much closer game until the Rangers bullpen imploded late. Arizona’s big hero was
starting pitcher Merrill Kelly who put up a dazzling pitching performance: 7.0 IP, 3 H, 1 ER, 7 Ks. It even felt like he could have stayed in there longer if
necessary. Easily the player of the game.
</item 150>

<item 151>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
Nathan Murphy, who took no further part in the grand final after being concussed in a clash with Brisbane’s Linc McCarthy, spared a thought for all three
players amid the post-match chaos. “It was pretty emotional seeing them. You go from one high like myself to a low like theirs,” Murphy said. “You’ve got to put
yourself in their shoes, and see that, but they’re so good. They’re turning it into a positive, and they’re just happy for everyone else’s success, so it’s
awesome.” The trio’s grand final heartbreak sparked renewed debate about whether every player on the list should receive a premiership medallion, or at least
those who played a certain number of games. First-year Magpie Oleg Markov has experienced both sides of the ledger. He played in Saturday’s premiership, but
missed out on all three Richmond flags (2017, 2019 and 2020) despite playing senior games in each of those years.
</item 151>

<item 152>
NBL Round 5: Harvey hits Hail Mary for Hawks to topple Taipans at the buzzer, Cheatham injured as Sixers upset Breakers (The Roar | Sports Writers Blog,
2023-10-26T21:11:37+00:00)
Without Miller running the point, the home side’s offence suddenly looked shaky in the third term as Sydney briefly took the lead on a Hogg triple.

The undermanned Taipans responded with a 15-0 burst either side of three-quarter time, highlighted by Swedish young gun Bobi Klintman’s thunderous dunk down the
middle over rival Next Star Alex Toohey.

Down by 14, Sydney closed the gap to four points before unsportsmanlike fouls against Denzel Valentine and Makuach Maluach ended their revival.

Lamenting “the defensive mistakes that we made”, Kings coach Mahmoud Abdelfattah added: “They made more plays than we did, they got to the 50/50 balls and they
stuck together.

“Kudos to them, they deserved it.”
</item 152>

<item 153>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
— Jung gets moved over to third on a chopper by Heim, who is out at first. Leody Taveras has a two-out RBI opportunity.

8:31 p.m. — Miguel Castro is in to face Heim with one out and Jung at second.

8:29 p.m. — Mantiply quickly strikes out Lowe for the first out of the inning, and that will be the end of his day.

8:27 p.m. — Keeping Mantiply in to face Josh Jung was not successful. Jung belts a double into the gap and gives Texas a leadoff runner in scoring position.
Mantiply will stay in to face Nathaniel Lowe.

8:25 p.m. — The Diamondbacks are sticking with Mantiply to start the second inning.

8:23 p.m. — Heim nabs Marte on the stolen base attempt! That'll end the inning.
</item 153>

<item 154>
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
</item 154>

<item 155>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Rangers 5, Diamondbacks 0

8:43 p.m. 2-RUN HOME RUN — Corey Seager has broken this game open! The 2020 World Series MVP has three hits in this series, but they're all home runs. He takes
Kyle Nelson deep and gives the Rangers a commanding 5-0 lead.

COREY SEAGER STRIKES AGAIN 💥



📺: FOX pic.twitter.com/oKytcm45H6 — FOX Sports: MLB (@MLBONFOX) November 1, 2023

Rangers 3, Diamondbacks 0

8:39 p.m. 2-RUN TRIPLE — There goes Semien! He hits on just inside the foul line, and it takes an eternity for Lourdes Gurriel Jr. to get to it. Two runs score.
It's 3-0, Rangers.

2-run triple for Marcus Semien!



The @Rangers came out swinging!
</item 155>

<item 156>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
J’Noemi Anderson is tackled by a group of Dockers. Credit: AFL Photos The Dockers dominated the Saints from the start to win 6.9 (45) to 3.3 (21) at Fremantle
Oval. Having been on the verge of making their first finals appearance, St Kilda (4-4) could now miss the top eight even if they beat the fourth-placed Brisbane
Lions and the ninth-placed Carlton.

Dana East was everywhere for Fremantle, leading the game in disposals (19) and contested possessions (11), alongside Orlagh Lally (19 disposals, five
clearances). Jamiee Lambert was the shining light for the otherwise subdued Saints, collecting a game-high seven clearances and 13 contested possessions. Docker
Hayley Miller hunts a loose ball against St Kilda. Credit: Getty Fremantle flew out of the gates from the first siren, producing their highest-scoring quarter
of the season with 26 points in the opening term.
</item 156>

<item 157>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
First inning: Rangers 0, Diamondbacks 0

8:15 p.m.: Bottom of 1st — Max Scherzer got Corbin Carroll to ground out to short, but he walked Ketel Marte to give the Diamondbacks the first baserunner of
the game. Scherzer almost immediately avoided any trouble, forcing Gabriel Moreno to ground into a 5-4-3 double play two pitches later to end the inning.

8:08 p.m.: Top of 1st — Brandon Pfaadt breezes through the top of the Rangers' order with ease. Marcus Semien popped out to right, Corey Seager grounded out to
first base on a first-pitch sinker and Adolis Garcia flew out to center. Pfaadt only needed 10 pitches to get through the top of the first.

Pregame

3:29 p.m.: After only scoring one run in Game 2, the Rangers will make a slight tweak to the lineup.
</item 157>

<item 158>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
He has been part of the Sydney Swans’ Academy since the under-10s.

Weapon: Contested ball-winning ability

AFL player comparison: Tim Taranto (Richmond)

Lance Collard

State: Western Australia

State League Club: Subiaco

Community Club: North Beach

Date of Birth: 26/03/05

Height: 180cm

Small forward who is extremely dangerous around goals. Booted 39 goals in 16 matches in Western Australia’s pathway this year where he played predominantly at
Colts level. Also represented his state in three games at the National Championships which gave him a taste of playing against the nation’s best. He then
highlighted his potential by kicking five-goal bags in three of the final five games of the WAFL Colts season.
</item 158>

<item 159>
‘So used to seeing us winning’: Healy denies Aussie era ending after India loss, calls for more Tests (The Roar | Sports Writers Blog,
2023-12-24T22:28:25+00:00)
Alyssa Healy has rejected any suggestion Australia’s stranglehold on international women’s cricket is slipping, saying their Test loss to India is barely a blip
on the team’s record.

Australia stumbled to their first Test defeat to India by eight wickets in Mumbai on Sunday, after being outplayed by the hosts in foreign spinning conditions.

The loss comes after one of the more difficult periods for the Australian side in the past six years, with the retirements of Meg Lanning and Rachael Haynes.

Facebook Twitter Whatsapp Reddit Email Share

After winning their fourth straight global ICC event earlier this year in the 50-over World Cup, Australia retained the Ashes via a drawn multi-format series in
England in July.

That tour included losing four of six white-ball matches, with Australia’s win in the Test enough to have them level on points with England and hold onto the
trophy.
</item 159>

<item 160>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
ET.

How to watch the 2023 World Series

Channel: Fox (U.S.) | Sportsnet (Canada)

Fox (U.S.) | Sportsnet (Canada) Live stream: Fox Sports app, Fubo (U.S.) | Sportsnet NOW (Canada)

Fox will carry the full World Series between the Rangers and Diamondbacks. Joe Davis will be handling play-by-play, while John Smoltz will provide commentary.
Ken Rosenthal and Tom Verducci will be reporting from the dugouts.

For those who have cut the cord on cable, fans can find the game on the Fox Sports app or with Fubo, which offers a free trial. Canadian viewers can find the
game on Sportsnet or on Sportsnet NOW.

MLB playoff schedule, results

(All times Eastern)

American League

Wild Card

Date Result Oct. 3 Rangers 4, Rays 0 Oct. 3 Twins 3, Blue Jays 1 Oct.
</item 160>

<item 161>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
: Top of 3rd — Corey Seager rips a two-run home run! The Rangers produce some two-out magic as Seager smokes an inside changeup 421 feet over the right field
wall to give Texas a 3-0 lead.

8:41 p.m.: Top of 3rd — Marcus Semien comes up clutch with a single to left center! The star 2B has been struggling this postseason but he delivered here,
driving in Nathaniel Lowe to give the Rangers a 1-0 lead.

8:39 p.m.: Top of 3rd — Brandon Pfaadt struck out Josh Jung swinging and got Leody Tavares to ground out to second but Nathaniel Lowe advanced to third. He is
90 feet away with two outs and Marcus Semien is coming to the plate.

8:36 p.m.: Top of 3rd — Nathaniel Lowe gets the Rangers going right away with a double to right center field.
</item 161>

<item 162>
Ground-breaking Gold Coast: Suns make AFLW finals for a second time (The Age, 2023-11-03T23:45:04+00:00)
Lions duo Charlotte Mullins and Ruby Svarc celebrate. Credit: Getty Images The Lions got the game on their terms early with five repeat entries into the
attacking 50m in the opening 10 minutes of the game. Davidson and Ellie Hampson drew first blood before Casey Sherriff kicked Melbourne’s opening goal.

Tayla Harris, Tyla Hanks and Hore slotted a goal each in the second term to put their side ahead. Crumbling under the Brisbane attack, the visitors conceded
four unanswered goals from Taylor Smith, Sophie Conway (two goals) and Ruby Svarc while remaining goalless in the third term. Midfield stars Olivia Purcell (14
contested possessions) and Tyla Hanks (11) showed their mettle as they attempted to drag their side over the line, but the Demons were outclassed and sorely
missing Paxy Paxman (hamstring). Melbourne could be without Maeve Chaplin in their finals campaign, after the defender sustained a concussion injury in the
third term.
</item 162>

<item 163>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
7:35 p.m. — For all of the Rangers' losses, a win tonight with Nathan Eovaldi and Jordan Montgomery in line to start the next two games would put Texas in a
terrific position.

7:18 p.m. — Max Scherzer is also off the World Series roster for Texas. He's been replaced by Brock Burke.

7:07 p.m. — It's being reported that Adolis Garcia is off the World Series roster. His season is over. Ezequiel Duran has been added to the roster.

6:45 p.m. — Look who spent some time together before Game 4? The Diamondbacks are earning Chris Russo's trust.

6:25 p.m. — Bruce Bochy said he's anticipating making a roster decision on Adolis Garcia tonight. Garcia has a moderate oblique strain.

5:10 p.m. — Adolis Garcia is not in the lineup for Texas.
</item 163>

<item 164>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
Quince paste and hand-picked grapes have played a part in helping the Sydney Swans launch themselves to the top of the AFLW attendance charts, less than two
years after their first match in the women’s league.

The Swans play their final home match of the regular season this weekend with an average attendance of 4,365 from four games so far – 124 more than the next
best club Adelaide – and a marquee pride match against Collingwood at Henson Park to come on Sunday where a crowd in excess of 4,000 is expected.

The club’s focus has been to target local communities and make match days compelling for fans on and off the field, according to executive GM of marketing at
the Swans, Loretta Johns.

“Our team has put a lot of work into sourcing some wonderful food offerings, entertainment and activities for kids, while we’ve had a local focus in promoting
our games,” she said.

Fans of Australian rules football in the Harbour City have a reputation for being fickle.
</item 164>

<item 165>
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
</item 165>

<item 166>
Ange aghast as Spurs suffer ‘unbelievable’ West Ham turnaround – with two of the worst goals you’ll see (The Roar | Sports Writers Blog,
2023-12-07T22:28:31+00:00)
It’s game management.

Advertisement

“They go ahead and they’re already winning the game but they try and win it again and again and leave themselves open. Jarrod Bowen was outstanding out there
and you can really exploit them. They leave space and they make poor decisions on the ball and it’s costing them at the moment.”

Spurs had rebounded from three consecutive defeats with a stirring 3-3 draw at Manchester City over the weekend, but are now outside the Champions League
qualification spots in fifth place – and level with Manchester United.

1 – Tottenham are the first side in Premier League history to…



…fail to win five consecutive games despite going 1-0 up in each match.



…lose three consecutive home games despite going up 1-0 up in each match.
</item 166>

<item 167>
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
</item 167>

<item 168>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
Even though they out-hit the Rangers, Arizona's bats hardly put any pressure on Texas' pitching.

MORE: Watch 2023 World Series games live with Fubo (free trial)

If you missed any of the action from Game 3 where the Rangers took a 2-1 series lead over the Diamondbacks, The Sporting News had you covered with live updates
and highlights below.

Rangers vs. Diamondbacks final score

1 2 3 4 5 6 7 8 9 F Rangers 0 0 3 0 0 0 0 0 0 3 Diamondbacks 0 0 0 0 0 0 0 1 0 1

World Series result, highlights from Game 3

(All times are Eastern.)

Ninth inning: Rangers 3, Diamondbacks 1

10:56 p.m.
</item 168>

<item 169>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
21. New York Jets 4-5 (18)

Aaron Rodgers can't come back soon enough, and going for a December miracle might be too late after two straight key losses to the Chargers and Raiders. Zach
Wilson will always cap the potential of a talented offense that keeps making mistakes. The Bills and Dolphins in back-to-back division games next might be their
season.

22. Denver Broncos 4-5 (24)

The Broncos got another big win against a AFC power, sandwiching their Week 9 bye with upsets over the Chiefs and Bills. The offense has hit a balanced grooved
with Russell Wilson and the defense is making a lot more plays, too.

23. Washington Commanders 4-5 (21)

The Commanders should be pleased about Sam Howell and the offense showing more fight with additional weapons and the running backs look better all-around again.
But the reeling defense and pass protection continue to be un-winnable assets.

24.
</item 169>

<item 170>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
— Smith strikes out Carroll, and the Rangers are an out away from a 3-1 series lead.

11:14 p.m. — Marte swings at a pitch well out of the zone and strikes out.

11:13 p.m. — Perdomo singles into the gap and sends Lawlar over to third. Arizona has a little something brewing here.

11:12 p.m. — Lawlar with a very professional plate appearance for a player who was just called up in September. He starts the inning with a walk.

11:09 p.m. — It'll be rookie Jordan Lawlar facing Will Smith to lead off the inning.

11:07 p.m. — Chris Stratton warmed up to start the inning, but Bruce Bochy is making a change after seeing Pavin Smith enter as a pinch-hitter.

11:04 p.m. — Jung quickly grounds into an inning-ending double play.
</item 170>

<item 171>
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
</item 171>

<item 172>
Comeback kings Richmond take the AFLW points in Cairns (The Age, 2023-10-20T23:51:34+00:00)
The Lions’ Orla O’Dwyer speeds away against the Crows. Credit: Getty Images Adelaide started fast but the game evened up as the Lions had the better of the
second quarter with three goals to one. The Crows then took back control in the third with three goals to none, which set the stage for a tense final term. The
fourth quarter was a heated arm wrestle, and scores were tied with four minutes left on the clock. The Lions’ Bella Dawes kicked the only goal of the last term,
but it was a series of behinds in the final minutes that won the game for them, including one from Lily Postlethwaite that broke the stalemate.

Adelaide’s Niamh Kelly navigates her way through traffic against brisbane. Credit: Getty The two sides have had intense battles in the competition’s history,
including two grand finals, and this was no different.
</item 172>

<item 173>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
The Rangers found themselves one strike away from a championship twice in 2011. They couldn't finish the job. On Wednesday night, they'll have a chance to
avenge that painful finish.

Texas found out before Tuesday's Game 4 that slugger Adolis Garcia's season was over, but a talented lineup didn't miss a beat. The Rangers erupted for five
runs in the second inning and five more in the third, bludgeoning Arizona's bullpen to take a 10-0 lead in the blink of an eye.

Corey Seager came through with his third home run of the series, while Marcus Semien drove in five of the Rangers' first 10 runs — including a three-run blast
that put Texas up by double digits.

FAGAN: Three things Diamondbacks need to flip script on World Series

The Diamondbacks have earned a reputation for not backing down, and to their credit, they didn't.
</item 173>

<item 174>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
Advertisement

“I thought his energy was good,” Bruton said of his prized recruit.

“With more time to settle in, the better he’ll become.”

© AAP
</item 174>

<item 175>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Weapon: Clean hands and vision

AFL player comparison: Hugh McCluggage (Brisbane Lions)

Taylor Goad

State: South Australia

State League Club: South Adelaide

Community Club: Willunga

Date of Birth: 28/04/05

Height: 206cm

Developing ruckman who only began to focus on a potential AFL career this year after initially applying his natural talent to basketball. Showed splendid
improvement throughout the season playing at under-18 level for his state and club. Was particularly impressive in South Adelaide’s premiership campaign where
he averaged 10.4 disposals, 25 hitouts and 2.2 marks in 13 matches. Both his standing vertical jump of 74cm and 20m sprint time of 2.965 seconds were ranked in
the top 10 at the national Draft Combine and gave distinct indications of his elite athletic tools.
</item 175>

<item 176>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
“Even at Henson Park [the Swans’ other home ground in Sydney’s gentrified inner west], they’ve gone to microbreweries in the local area and invited them in, but
also promoted through their clientele to come to the football.”

The Swans forward Bella Smith said the players were proud of the club’s attendance record, and were grateful for the support. “We get there two hours before the
start of the game and the hill [at Henson Park] is bare. When you come out for the first team warm-up, the hill is slowly filling and then by the time the first
bounce gets around, it is full,” she said. “You can hear it, the atmosphere is amazing.”

The average attendance for the AFLW is a little over 2,500 a match this year, tracking approximately on par with previous seasons and with a finals uptick
likely to come.
</item 176>

<item 177>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Christian Walker had a chance to turn two but couldn't hold onto the ball. The Rangers have the bases loaded with one out.

8:59 p.m. — Lowe keeps the line moving and laces a single up the middle. The Rangers have two runners on with one out. This one could get even more out of hand
for Arizona. Kyle Nelson's night is done.

8:58 p.m. — Jung hits a one-out single for his second hit of the night.

8:53 p.m. — Thomas flies out to left to end the inning.

8:51 p.m. — Gurriel hits a two-out single to give the Diamondbacks a pulse. That'll bring up Alek Thomas.

8:49 p.m. — Heaney notches two quick outs to start the bottom of the second.

8:44 p.m. — The inning ends on a nice throw by Emmanuel Rivera, but what an inning it was for Texas with five runs.
</item 177>

<item 178>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
“We’ll continue to keep building the base and keep building the foundations and have it not just strong at year seven, season eight, but strong for generations
to come.”

In a bid to improve the spectacle of the AFLW, the league introduced longer quarters this year and an interchange cap to help increase scoring. The effect,
according to Livingstone, has been positive.

“We’ve increased game time by eight minutes per match, on average, and we’ve had record scores across the rounds,” she said. “Whereas leading into the season we
hadn’t scored more than 100 goals in a round, we’ve regularly been scoring over 100 goals in a round.”

The Swans recorded their highest total last round, in their 14-12-96 to 6-3-39 defeat of the Western Bulldogs, the league’s winless bottom side. Molloy recorded
17 score involvements to set a new AFLW mark.

But Livingstone said the AFL was happy with the level of competition.
</item 178>

<item 179>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
Better teams have been left out in the past than this Alabama team because losses had consequences.

Alabama’s loss to Texas didn’t have a consequence because we’re enamored with the SEC and what it means to beat Georgia. It didn’t matter that Alabama — though
perceived to be an entirely different team in September — lost to the Longhorns. That game could have been a Playoff game in September. It turns out it was an
exhibition.

There are plenty of people who are against the expansion of the field to 12 because of the sanctity of the regular season. But if the games in the regular
season aren’t going to matter when it comes to picking the final four, then there are no consequences for expanding to 12.

Advertisement

The regular season didn’t decide who made it this year. Thirteen people did.

The games mattered. The results didn’t.

(Photo of Mike Norvell: Isaiah Vazquez / Getty Images)
</item 179>

<item 180>
Which M.L.B. Playoff Team Has the Most Daunting Home Field? We Ranked Them. (The New York Times, 2023-10-08T21:56:00+00:00)
No. 7: Texas Rangers Team Venue Opened Capacity Att. (2023) Rangers Globe Life Field 2020 40,300 31,272

Memorable postseason moment: There have been 16 postseason games in Globe Life Field history, but the Rangers have never appeared in a playoff game at their
new-ish home. How did that happen? Well, 2020. It was a weird time. The Dodgers played in all 16 of those during the 2020 expanded playoffs, sweeping the Padres
in the NLDS, going seven games with the Braves in the NLCS and then winning the World Series.

Our take: This is the great unknown. Globe Life Field opened in a season that had no fans, and it remained open for losing seasons in 2021 and 2022. Saturday
will be our first look at the place when the home team is actually playing meaningful baseball in October. Hard to rank it any higher until we know what we’re
dealing with.
</item 180>

<item 181>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Stroud leading their offense and now they've found some running game, too. The defense is just making enough plays to put them in position to win high-scoring
games. Houston is a legitimate playoff contender under rookie coach DeMeco Ryans.

14. Cincinnati Bengals 5-4 (7)

The Bengals are battling some key injuries, leaving them much less room for error. Unfortunately, Joe Burrow made key mistakes and the defense wilted against
run and pass at home in the loss to the Texans.

15. Buffalo Bills 5-5 (12)

The Bills fell right into the trap game against the Broncos at home, losing because of more mistakes from Josh Allen. The defense can't tolerate those mistakes
with all of its injuries.

16.
</item 181>

<item 182>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
The Rangers continue to be unstoppable road warriors.

Texas picked up its ninth consecutive road victory in these playoffs after defeating the Diamondbacks in Game 3 of the World Series, 3-1.

The Rangers were powered by some two-out magic in the third inning, as Marcus Semien finally found his bat with an RBI single before Corey Seager demolished a
two-run home run 421 feet to right field.

Jon Gray got credited with the win after Max Scherzer was pulled from the contest with a lower back injury through three scoreless innings. Gray was fantastic
in a surprise relief appearance, throwing three scoreless innings with three strikeouts and just one hit allowed.

The Diamondbacks' offense struggled to string together hits and couldn't cash in when they had runners in scoring position. Even though they out-hit the
Rangers, Arizona's bats hardly put any pressure on Texas' pitching.
</item 182>

<item 183>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.25 GMT Diamondbacks 4-1 Rangers, top 8th What if you appeared in a World Series game and didn’t get a chance to hit? Well, it looks like Emmanuel
Rivera is in to hit with Pérez in the game. Ah, managerial chess matches, how I loathe thee. Once again, that runner is still on second and there are still two
outs. Pérez gets a strike on his first pitch to Rivera and then uncorks three straight pitches that aren’t in the zone before Rivera swings and misses to make
it a full count. He waits for the next pitch and takes a walk. So that’s runners on first and second with two outs now.



29 Oct 2023 02.21 GMT Diamondbacks 4-1 Rangers, top 8th Oh hey, a rare Diamondbacks pinch-hitter. Welcome to the World Series, Pavin Smith! Meanwhile, Stratton
is out of the game now and pitcher Martín Pérez is coming in.
</item 183>

<item 184>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
A tough break for the Diamondbacks.

10:49 p.m.: Bottom of 9th — Rangers closer José Leclerc is in to try and secure the save.

10:46 p.m.: Top of 9th — Nathaniel Lowe hit a comebacker at Andrew Saalfrank but the ball ricocheted right to Ketel Marte who pitched it to Christian Walker to
end the inning.

10:44 p.m.: Top of 9th — Jonah Heim struck out swinging and with two outs, that'll do it for Luis Frias. LHP Andrew Saalfrank will come in to face LHH Nathaniel
Lowe to try and close out the inning.

10:39 p.m.: Top of 9th — Mitch Garver flew out to center and the Diamondbacks almost caught Evan Carter slipping, nearly doubling up the rookie at first.
Arizona challenged to see if Carter touched second base on his way back but the challenge was unsuccessful.

10:35 p.m.
</item 184>

<item 185>
NBL Round 4: Creek pours in points as Phoenix swamp Sixers, CJ claims Kings didn’t look after DJ (The Roar | Sports Writers Blog, 2023-10-19T21:03:08+00:00)
A third straight defeat for the Wildcats has them struggling at 2-4 this season.

Coach John Rillie is focused know they aren’t playing well and the improvement needs to start offensively.

“We’re not playing good basketball at this point in time,” Rillie said.

“An area we need to improve on is our offence. That’s where we have to find some type of rhythm and we’ve yet to do that in these last couple of games.

Advertisement

“The game’s played at both ends and you need to find a rhythm to generate some natural enthusiasm, and we haven’t been able to do that for good stretches.”

Brisbane coach Justin Schueller always knew losing his superstar centre Baynes with a five-game suspension was going to be challenging, but that was magnified
on Saturday night.
</item 185>

<item 186>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.50 GMT Diamondbacks 7-1 Rangers, top 9th Thomas is up with two on and one out. He grounds out on two pitches, moving the runners into scoring
position.



29 Oct 2023 02.49 GMT Diamondbacks 7-1 Rangers, top 9th Gurriel hits a single to centerfield, Peterson advances on the play.



29 Oct 2023 02.48 GMT Diamondbacks 7-1 Rangers, top 9th Jace Peterson is getting a pinch-hitting opportunity here for Arizona. It’s kind of like a basketball
game now here where the coaches empty out the bench. Peterson works a full count before hitting into a fielder’s choice. Walker is erased on the play. So it’s
one down with Peterson on first.
</item 186>

<item 187>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
But more modest attendances in subsequent games, including two sub-2,000 crowds in Perth, suggest the popularity of the Matildas’ run to the semi-finals has
only had a limited impact on support for domestic women’s sport.

skip past newsletter promotion Sign up to Australia Sport Free newsletter Get a daily roundup of the latest sports news, features and comment from our
Australian sports desk Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see
our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google
reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Livingstone said the “green and gold fever” associated with the Women’s World Cup was a one-off and the AFL has plans in place for long-term growth.
</item 187>

<item 188>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 3 (Sporting News, 2023-10-30T22:00:02+00:00)
😮🛑



📺: FOX pic.twitter.com/wXM9RbieFp — FOX Sports: MLB (@MLBONFOX) October 31, 2023

8:25 p.m.: Bottom of 2nd — Christian Walker smoked a first-pitch fastball off the wall to right center for a double to lead off the bottom of the second.

8:22 p.m.: Top of 2nd — Rangers star rookie Evan Carter led off the top of the second with a hard-hit single to right center, but Mitch Garver topped a grounder
to Brandon Pfaadt for a 1-4-3 double play. Jonah Heim flew out to center to end the inning. Pfaadt has only needed 18 pitches to get through his first six
batters.

First inning: Rangers 0, Diamondbacks 0

8:15 p.m.
</item 188>

<item 189>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
But the reeling defense and pass protection continue to be un-winnable assets.

24. Atlanta Falcons 4-5 (20)

The Falcons were forced into another QB change because of injury. They found a few more answers offensively but that position still made it an overall mess. The
defense also doesn't seem to be well prepared to different styles of offenses.

25. Green Bay Packers 3-6 (25)

The Packers saw some improved work from Jordan Love and his young weapons as they spread the ball well in the passing game, but the run defense woes and key
holes in coverage have all but doomed their playoff hopes.

26. Los Angeles Rams 3-6 (26)

The Rams are hoping to find a few more answers during a bye, as Sean McVay has seen his good coaching job earlier in the season go by the wayside with key
offensive injuries.
</item 189>

<item 190>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
He also impressed for the Australia under-18 team in its second match against Carlton’s VFL side at Marvel Stadium, gathering 26 disposals and six clearances to
claim the medal as his team’s best player.

Weapon: One-touch hands and creativity

AFL player comparison: Touk Miller (Gold Coast Suns)

Advertisement

Ryley Sanders

State: Tasmania

State League Club: Sandringham Dragons

Community Club: North Launceston

Date of Birth: 21/01/05

Height: 185cm

Strong-bodied midfielder who is powerful and courageous in his attack on the ball and the pressure he exerts on the opposition. Strong two-way running is
another feature of his game and was on display in dominating for the Allies at the National Championships, averaging 35 disposals at 80 percent efficiency, 14.5
contested possessions, five clearances and four tackles to win the Larke Medal as the best and fairest player.
</item 190>

<item 191>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
11:04 p.m. — Jung quickly grounds into an inning-ending double play. Now the Diamondbacks just need six runs in the bottom of the ninth to extend the game.

11:02 p.m. — Saalfrank hits Carter, a call that is upheld after Torey Lovullo asked for a review.

10:59 p.m. — After Garver strikes out, Andrew Saalfrank is coming in to face Evan Carter.

10:56 p.m. — Seager leads off the ninth with a ground-rule double.

10:54 p.m. — Thomas hits a bouncer that ends the inning.

10:52 p.m. 3-RUN HOME RUN — Snakes alive? Gurriel launches a 3-run home run to give the crowd something to cheer about. The Rangers' lead is cut to six.

Rangers 11, Diamondbacks 2

10:50 p.m.
</item 191>

<item 192>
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
</item 192>

<item 193>
World Series Game 2: Arizona Diamondbacks v Texas Rangers – live (The Guardian, 2023-10-28T23:00:28+00:00)
29 Oct 2023 02.09 GMT Diamondbacks 4-1 Rangers, bottom 7th Two out, nobody on in the bottom of the seventh. Heim is up to the plate for Texas and he gets ahead
of the count 2-0 before looking at his first strike. 2-1. Kelly’s next pitch is a ball, 3-1. Could this be a rare walk? Nope, Heim watches two straight strikes
to end the inning. The Rangers have just six outs to play with to score three runs. Can they pull of late-inning magic again?
</item 193>

<item 194>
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
</item 194>

<item 195>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
10:20 p.m. — Cody Bradford is into the game to pitch for Texas.

10:17 p.m. — Nelson still gets through the inning unscathed as he preserves what's left of the Diamondbacks bullpen for Game 5.

10:15 p.m. — The first baserunner allowed by Nelson is Josh Jung, who has a three-hit night for the Rangers.

10:09 p.m. — It's just not the Diamondbacks' day (if you couldn't already tell). Gurriel grounds into an inning-ending double play to end that threat.

10:07 p.m. — Walker and Pham put back-to-back singles on the board with one out.

10:01 p.m. — Nelson strikes out Seager, whose World Series MVP case might be hurt by the fact he's hitting under .200 in the series. Onto the bottom of the
sixth.

9:59 p.m.
</item 195>

<item 196>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
Moreno scores to put Arizona on the board.

9:33 p.m. — Tommy Pham works a 3-1 count, but Heaney comes right back and strikes him out looking.

9:30 p.m. — Walker quickly lines one down the left field line for a double. The Diamondbacks have runners on second and third with nobody out.

9:29 p.m. — Moreno walks to open the bottom of the fourth.

9:27 p.m. — Nelson retires Carter and Jung, so it's a much-needed quick inning by Diamondbacks pitching. Now it's just up to Arizona's offense to put up 10 or
so runs.

9:24 p.m. — Ryne Nelson strikes out Garver to open the fourth.

9:20 p.m. — Nathaniel Lowe makes the play to retire Carroll, and that will bring the Rangers back up to bat with a 10-0 lead.

9:17 p.m.
</item 196>

<item 197>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
But they also haven’t really beaten anyone. They were down 14 points to Carolina. Do you think they are coming back from 13 down against Philly? In my opinion,
no.”

Advertisement

• Dallas Cowboys: Is this team any better than previous Dallas teams that fell short?

What I think: It’s a tough time to evaluate the Cowboys fairly because they were so bad against San Francisco on a big stage in their most recent game. I just
don’t see where Dallas is better or going to get considerably better, especially on offense. And every time they enjoy success, they seem to enjoy it a little
too much. That is a reflection of their owner.

Exec comment: “Run defense and consistency on defense, and then offensively, what is their identity? They just are not very good. Their best games are when they
play great defense and get turnovers, but that is not going to happen enough, especially against the good teams.”

• Detroit Lions: Have they fixed their defense?
</item 197>

<item 198>
ASX rises after Wall Street gains on rate optimism; Oil drops (The Sydney Morning Herald, 2023-10-10T23:50:33+00:00)
The laggards Meanwhile, healthcare companies (down 0.1 per cent) fell despite CSL (down 0.4 per cent) delivering broadly in line with expectations. Pro Medicus
(down 0.2 per cent) and Ramsay Health Care (down 0.5 per cent) also fell. Bendigo and Adelaide Bank (down 1.3 per cent) and Westpac (down 0.2 per cent) were
among the biggest large-cap decliners, while Bank of Queensland shed 6.9 per cent after missing consensus expectations. Lithium miner Liontown (down 3.3 per
cent), TPG Telecom (down 1.3 per cent) and gold miner Northern Star (down 1 per cent) were also among the biggest large-cap decliners.

The lowdown TMS Capital portfolio manager Ben Clark said the Australian sharemarket was stronger on the back of a calming bond market and positive lead from
Wall Street, as well as positive news out of China.
</item 198>

<item 199>
Who’s the next Gawn, Grundy or Dusty? AFL’s talent guru names top 40 draft prospects and compares them to current stars (The Roar | Sports Writers Blog,
2023-11-15T23:48:27+00:00)
Was also named captain of the All Australian team after leading the Allies to their first title. Caught the eye with a strong performance for the Australia
under-18 team in its representative match against Port Adelaide’s SANFL side and backed it up in the second match against Carlton’s VFL side where he collected
24 disposals to be one of Australia’s best in victory. Finished the year as a back-to-back Coates Talent League premiership player with the Sandringham Dragons
where he averaged 31 disposals across nine matches.
</item 199>

<item 200>
World Series 2023 live score: Rangers vs. Diamondbacks updates, highlights, results from Game 4 (Sporting News, 2023-10-31T22:00:04+00:00)
15 Rangers at Astros 8:15 p.m. Fox TEX 2, HOU 0 (TEX, 1-0) Oct. 16 Rangers at Astros 4:37 p.m. Fox or F TEX 5, HOU 4 (TEX, 2-0) Oct. 18 Astros at Rangers 8:03
p.m. FS1 HOU 8, TEX 5 (TEX, 2-1) Oct. 19 Astros at Rangers 8:03 p.m. FS1 HOU 10, TEX 3 (TIE, 2-2) Oct. 20 Astros at Rangers* 7:07 p.m. FS1 HOU 5, TEX 4 (HOU,
3-2) Oct. 22 Rangers at Astros* 8:03 p.m. FS1 TEX 9, HOU 2 (TIED, 3-3) Oct.
</item 200>
=== END ITEM id=b0e30e3110a14b51 ===
