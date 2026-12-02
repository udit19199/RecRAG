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

=== ITEM id=945ab2bfb8be8fcd ===
Gold sentences and facts:
Sentence 0: 8:31 p.m.: This time, Jones is halted almost as soon as he picked up the handoff from Williams, getting brought down by JD Bertrand for a loss of four and giving the Fighting Irish the ball at their own 33.
  Fact 0.0: At 8:31 p.m., Jones was halted almost as soon as he picked up the handoff from Williams.
  Fact 0.1: JD Bertrand brought Jones down for a loss of four.
  Fact 0.2: This gave the Fighting Irish the ball at their own 33.
Sentence 1: While he got the ball with his tackle, he followed through with extreme force straight onto both of Sterling's legs, and referee Michael Oliver was sent to the monitor.
  Fact 1.0: While making the tackle, the player who got the ball followed through with extreme force straight onto both of Sterling's legs.
  Fact 1.1: Referee Michael Oliver was sent to the monitor.

Retrieved items:
<item 1>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
9:35 p.m. — The Saints stop the Jaguars on third down, forcing yet another punt.

9:32 p.m. — Two completions, two first downs for the Jaguars. Most importantly, Kirk and Engram both got out of bounds, stopping the clock. The Jaguars have all
three timeouts with under two minutes to go.

Jaguars 14, Saints 6

9:29 p.m. — Field goal! Grupe hits his second field goal of the night, and the Saints add another three points to their score.

9:29 p.m. — New Orleans electing for the points, as Grupe comes out for a 35-yard attempt.

9:26 p.m. — The third down struggles continue for the Saints. Carr scrambles on third-and-eight, but only picks up three yards. It's clear that Carr and his
receivers aren't quite on the same page.
</item 1>

<item 2>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Colts

50 Odell Beckham Jr., Ravens vs. Rams

51 Jonathan Mingo, Panthers @ Saints

52 Jameson Williams, Lions @ Bears

53 Xavier Gipson, Jets vs. Texans

54 Jalen Guyton, Chargers vs. Broncos

55 Darius Slayton, Giants vs. Packers

56 Quentin Johnston, Chargers vs. Broncos

57 Trey Palmer, Buccaneers @ Falcons

58 K.J. Osborn, Vikings @ Raiders

59 JuJu Smith-Schuster, Patriots @ Steelers

60 DJ Chark, Panthers @ Saints

61 Wan'Dale Robinson, Giants vs. Packers

62 Khalil Shakir, Bills @ Chiefs

63 Alec Pierce, Colts @ Bengals

64 Justin Watson, Chiefs vs.
</item 2>

<item 3>
Canada vs Jamaica live score, updates, highlights, result from CONCACAF Nations League quarterfinal second leg (Sporting News, 2023-11-21T22:35:30+00:00)
Antonio was replaced by Salernitana striker Trivante Stewart, but he struggled and was himself withdrawn in the 81st minute. Demarai Gray could step in, but he
himself is struggling for fitness, and while he remains with the team he was not part of the first leg matchday squad. Another option is Colorado Switchbacks
forward Romario Williams, who scored 15 goals in 29 USL Championship matches this season.

Other injuries for Jamaica to contend with include Cory Burke and Amari'i Bell, who both miss out on this international window.

Jamaica projected starting lineup (4-3-3): Blake (GK) — Leigh, Bernard, Pinnock, Lembikisa — Latibeaudiere, D. Johnson, Bailey — Reid, Nicholson, R. Williams.
</item 3>

<item 4>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
49ers

26 Javonte Williams, Broncos vs. Browns

27 AJ Dillon, Packers @ Lions

28 Jerome Ford, Browns @ Broncos

29 Devin Singletary, Texans vs. Jaguars

30 Kareem Hunt, Browns @ Broncos

31 James Cook, Bills @ Eagles

32 Jaylen Warren, Steelers @ Bengals

33 Najee Harris, Steelers @ Bengals

34 Khalil Herbert, Bears @ Vikings

35 Tyler Allgeier, Falcons vs. Saints

36 Chuba Hubbard, Panthers @ Titans

37 Ezekiel Elliott, Patriots @ Giants

38 Latavius Murray, Bills @ Eagles

39 Roschon Johnson, Bears @ Vikings

40 Joshua Kelley, Chargers vs. Ravens

41 Keaton Mitchell, Ravens @ Chargers

42 Ty Chandler, Vikings vs. Bears

43 Dameon Pierce, Texans vs.
</item 4>

<item 5>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It led to two fourth quarter touchdowns by New Orleans that tied the game with less than six minutes to go, and the momentum had fully shifted at Caesers
SuperDome to the home side.

That was until Christian Kirk came through for the Jaguars. After the two sides exchanged punts, the wide receiver broke loose for a 44-yard touchdown,
re-taking the lead for Jacksonville with 3:08 left to go.

The Saints nearly tied the game up in the final seconds of the game. Tight end Foster Moreau had a touchdown in his fingertips on third-and-goal, but he could
not come up with the catch. A pass to Chris Olave on fourth down was broken up, as the Jags held on for the win.

POWER RANKINGS: Where Saints, Jaguars check in among NFL's best teams entering Week 7

The Sporting News provided updates and highlights from Jaguars vs. Saints on Week 7 "Thursday Night Football."

Jaguars vs.
</item 5>

<item 6>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
'Tis the season for horrors, and the Jaguars left New Orleans surviving a late scare against the Saints on "Thursday Night Football." '

Jacksonville improved to 5-2 on the season, as Doug Pederson's crew held off a late comeback attempt from New Orleans, emerging with a 31-24 victory. The win
pushes the Jaguars' winning streak to four games, while the loss dropped the Saints' record to 3-4.

The Jaguars controlled a majority of the game, getting out to an early lead in the first half and entering the fourth quarter up 24-9. At the time, the Saints
offense was completely out of sync, as quarterback Derek Carr had just thrown a pick-six to Foye Oluokun and was struggling to connect with any of his key
weapons, outside of running back Alvin Kamara.

However, Trevor Lawrence and the Jags let the Saints stick around, failing to put away the opposition.
</item 6>

<item 7>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
A statement opening drive from Jacksonville ends in an Etienne TD @swaggy_t1#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/Y0k3aMHhha — NFL (@NFL) October 20, 2023

8:22 p.m. — The speedy Jamal Agnew takes a reverse and races down to the Saints two-yard line. The Jaguars are threatening early.

The flip to Jamal Agnew gets the @Jaguars down to the 2.#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/AeSr88NtkK — NFL (@NFL) October 20, 2023

8:21 p.m. — The Jaguars keep the drive alive, as Lawrence finds Christian Kirk for 10 yards, picking up the fourth first down of the drive.
</item 7>

<item 8>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
It wouldn't make much sense for a four-win team to rush back its franchise player.

Patriots dual-purpose back Rhamondre Stevenson (ankle) suffered an injury on a nasty hip-drop tackle in New England's Week 13 loss to the Chargers. Bill
Belichick and company already noted that 'Mondre would miss multiple weeks, so we're bumping Ezekiel Elliott way up against the Steelers.

D'Andre Swift took a hard hit and exited Philadelphia's game late against the 49ers, but it's tough to know if he's actually hurt or was just kept out because
of the lopsided score. If Swift can't go in Week 14 against Dallas, Kenneth Gainwell and Boston Scott will split touches, with Gainwell likely garnering flex
value.

Jonathan Taylor underwent thumb surgery last week and is expected to miss a few weeks. Tough for Taylor owners to ride the home stretch of the regular season
without JT, but at least they could get him back for the end of the fantasy playoffs.
</item 8>

<item 9>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
He tries to find Evans up the middle, but Christian Roland-Wallace swats the ball out of Evans' hands to force the three-and-out.

8:31 p.m.: This time, Jones is halted almost as soon as he picked up the handoff from Williams, getting brought down by JD Bertrand for a loss of four and
giving the Fighting Irish the ball at their own 33.

8:31 p.m.: Jones is stopped a yard short on the third-down run, and the Trojans again face a fourth-and-1. The offense stays out on the field.

8:30 p.m.: Branch shows off his explosiveness, blazing ahead for 17 yards to set up a much more manageable third-and-3 at the Fighting Irish 31.

8:28 p.m.: Following an incompletion, Williams appeared to score a 38-yard rushing touchdown to tie the game at 10.
</item 9>

<item 10>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
The injury highlights the importance of handcuffs, as Zack Moss has put up multiple top-10 performances with and without Taylor this season.

Seattle's Kenneth Walker III (oblique) missed Week 12 and 13, and we're not confident in his ability to suit up against the hard-hitting 49ers coming off a big
win in Philly. Backup Zach Charbonnet exited early because of a knee injury against the Cowboys, putting his status in doubt, too. If both are out, DeeJay
Dallas would start and lead the backfield in touches.

Green Bay's Aaron Jones has a sprained MCL, and sources have revealed that the Packers continue to consider him week-to-week. He only logged four carries before
sustaining the injury in Week 11, then he sat for the Packers' Thanksgiving Day tilt with the Lions and their Sunday Night Football win over Kansas City. Why
rush him back if Green Bay is already winning games?
</item 10>

<item 11>
Patriots vs. Broncos live score, updates, highlights from NFL Sunday night football game (Sporting News, 2023-12-24T23:00:03+00:00)
Pregame: The Patriots OL in warmups appeared to be LT Vederian Lowe, LG James Ferentz, C David Andrews, RG: Sidy Sow and RT Mike Onwenu.

Pregame: Broncos inactives include TE Nate Adkins, OLB Nik Bonitto, QB Ben DiNucci, C Alex Forsyth, DE Elijah Garcia, OLB Thomas Incoom, S JL Skinner.

Pregame: The Patriots inactive include special teams captain Matthew Slater (hamstring) is inactive tonight, DT Sam Roberts, third QB/emergency Nathan Rourke,
WR JuJu Smith-Schuster (ankle), RB Rhamondre Stevenson (ankle), safety Jabrill Peppers (hamstring) and Hunter Henry (knee).

Pregame: Nathan Rourke impresses in the pregame with some one-handed grabs.

Nathan Rourke and Mac Jones: One-handed grabs in warmups.
</item 11>

<item 12>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Fantasy RB PPR Rankings Week 14: Who to start, sit at running back

Rankings based on full-point PPR scoring formats

Rank Player

1 Christian McCaffrey, 49ers vs. Seahawks

2 Austin Ekeler, Chargers vs. Broncos

3 Travis Etienne, Jaguars @ Browns

4 De'Von Achane, Dolphins vs. Titans

5 Raheem Mostert, Dolphins vs. Titans

6 Jahmyr Gibbs, Lions @ Bears

7 Alvin Kamara, Saints vs. Panthers

8 Saquon Barkley, Giants vs. Packers

9 David Montgomery, Lions @ Bears

10 Breece Hall, Jets vs. Texans

11 Bijan Robinson, Falcons vs. Buccaneers

12 Josh Jacobs, Raiders vs. Vikings

13 Rachaad White, Buccaneers @ Falcons

14 Tony Pollard, Cowboys vs.
</item 12>

<item 13>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Ultimately, the Tottenham defender would escape without further punishment for one reason: he missed. Just like Kai Havertz of Arsenal earlier this weekend, who
also remained on the pitch against Newcastle for a similar incident, Udogie's tackle would not reach the necessary threshold for a straight red as he did not
make full contact with Sterling.

NBC commentator Jon Champion, who has real-time access to the VAR communication, said that the review ultimately determined the tackle was an "upper-level
yellow card" that didn't quite meet the qualifications for a red.

Cristian Romero next to avoid straight red card despite review

Just four minutes later, another Tottenham defender would again get away with just a booking despite a VAR review for a possible red card.

Cristian Romero, often criticised for his reckless nature, had a kick-out at Levi Colwill in the 22nd minute behind the play while laying on the ground. He
kicked Colwill right in the calf, but no action was taken.

This passage of play was not reviewed by VAR.
</item 13>

<item 14>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
This passage of play was not reviewed by VAR. It's unclear exactly why, but an assumption can be made that the VAR official was likely not aware of the incident
until play had already restarted, at which point he cannot intervene. Those incidents have to be caught before play restarts, which is extremely difficult to do
as the game continues to flow.

🚨| Romero intentionally kicks Colwill but VAR have not checked it. pic.twitter.com/VCfMjmYEWR — CentreGoals. (@centregoals) November 6, 2023

Raheem Sterling goal disallowed

Chelsea were the next to see a goal chalked off, as Raheem Sterling's 21st minute equaliser was nullified on review. The decision came as Sterling's initial
effort, blocked by Pedro Porro, deflected straight back onto the arm of the Chelsea forward.
</item 14>

<item 15>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:40 p.m. — Fumble! Tevaughn Campbell runs into Agnew on the punt, forcing the Jaguars returner to muff the ball and the Saints recover yet again. Back-to-back
breaks for New Orleans, who takes over possession deep into Jacksonville territory with 3:36 left in the first quarter.

Jamal Agnew was ready to receive the punt but his own teammate came in and just completely took him out.



Some messy football.pic.twitter.com/UxavIZXbZf — Ari Meirov (@MySportsUpdate) October 20, 2023

8:40 p.m. — The Saints can't take advantage of the fumble, as the Jaguars force a three-and-out.

8:37 p.m. — Fumble! On the Jaguars first offensive play after the missed Saints field goal, Kirk loses control of the ball after securing a catch and the Saints
come up with the recovery. It was Paulson Adebo that punched the ball out.
</item 15>

<item 16>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Grupe doinks the extra point off the uprights and in to make it 24-16 with 14:21 left.

With DT Khalen Saunders lead blocking, Taysom Hill walks into the end zone 🙌#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/dsN6wkMGKb — NFL (@NFL) October 20, 2023

10:37 p.m. — The Saints toss it to Kamara, but he's chased down by the Evan Lloyd before getting over the end zone. New Orleans has to go for it on fourth down
from a yard out.

End of the third quarter: Jaguars 24, Saints 9

10:33 p.m. — Kamara is denied twice from two yards out, and that's how the third quarter ends.
</item 16>

<item 17>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Saints have been held without a touchdown through the first three quarters, but are knocking on the door with third-and-one.

10:32 p.m. — Rayshawn Jenkins take a bad penalty in the end zone for the Jaguars, hitting Foster Moreau late on an incomplete pass. The Saints move up to just
two yards out.

10:31 p.m. — Taysom Hill gets the call on back-to-back plays for the Saints. Taking it himself each time, he picks up gains of one and five to move the chains.

10:26 p.m. — Allen continues to be aggressive on fourth down. After a Kamara catch comes up two yards short, he takes a handoff on fourth down and moves the
chains. New Orleans has the ball at the Jaguars' nine-yard line with just over two minutes to go in the quarter.

10:25 p.m.
</item 17>

<item 18>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
It's clear that Carr and his receivers aren't quite on the same page. As the two-minute warning hits, it will be fourth-and-five for the Saints.

9:24 p.m. — This time, Allen's aggressive decision works, as the Saints get the first down thanks to a 17-yard catch and run by Kamara.

9:23 p.m. — The boos are raining down at the SuperDome, as it's another failed third down for the Saints. However, they are going to go for it on
fourth-and-three.

9:20 p.m. — The Saints defense comes through again for Dennis Allen and Co., forcing the second-straight, three-and-out for the Jaguars. A bad penalty by
Antonio Johnson on the punt gives the Saints extra yards, as he runs into returner Rashid Shaheed. It's a 15-yard penalty, and New Orleans starts at the
Jacksonville 46-yard line.

9:15 p.m.
</item 18>

<item 19>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
Soon after Jones was sent off in the first half, Luis Diaz scored to put Liverpool 1-0 up despite their disadvantage, but the flag went up for offside. Replay
seemed to show that Diaz was onside, but VAR Darren England ended his check without even drawing lines, and the decision stood.

The PGMOL issued a statement after the match stating the goal should have stood.

Manchester United 1-0 Wolves: August 14, 2023

After Onana clattered into Kalajdzic in the box, O'Neil thought a penalty would certainly be awarded. Instead, the Wolves manager received a yellow card on the
sidelines for his protests.

PGMOL's Jonathan Moss did apologise for the mistake after the match, which O'Neil said he appreciated.

Tottenham 2-1 Brighton: April 8, 2023

Chief Refereeing Officer Howard Webb had to give to Brighton an apology after they were denied a penalty in their away trip to Tottenham.
</item 19>

<item 20>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea have a THIRD goal disallowed as Sterling is offside 🤯 pic.twitter.com/brMes6qQQ7 — Mail Sport (@MailSport) November 6, 2023

Reece James avoids red card despite elbow to Destiny Udogie

While two Tottenham defenders escaped an early shower earlier in the match for incidents that could have potentially seen them off, Chelsea also had a player
avoid further punishment just before halftime.

Reece James caught Destiny Udogie in the face with a trailing elbow while challenging for a bouncing ball in the air. Referees have been strict with incidents
such as these, and it was surprising to see James get away with just a yellow card.

The incident was indeed reviewed, but the VAR official did not ultimately advise a check for Michael Oliver.
</item 20>

<item 21>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The two-minute warning hits with the Saints having the ball at the Jaguars' 41-yard line.

Jaguars 31, Saints 24

11:12 p.m. — Touchdown! Kirk sends the SuperDome into silence, as he takes a short-yard pass from Lawrence and weaves through the Saints defense for a 44-yard
touchdown. Jacksonville finally cracks through a New Orleans defense that had its number in the second half to retake the lead with 3:08 to go.

Christian Kirk is fast and the Jaguars have the lead 💯#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/SQfWTMpTUg — NFL (@NFL) October 20, 2023

11:06 p.m. — Just like that, the Saints are forced to punt after three plays, but the concern is Carr.
</item 21>

<item 22>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Tampa Bay has a pretty good run defense, so Allgeier can't be trusted outside of a desperate flex play with his nine average touches over the past two weeks.

What are the biggest RB injuries in Week 14?

Derrick Henry (head/neck), Rhamondre Stevenson (ankle), Kenneth Walker III (oblique), Aaron Jones (knee), D'Onta Foreman (ankle), and D'Andre Swift
(undisclosed) are all "questionable," at best, to suit up this week. We know for sure Stevenson will be out, but we'll have to monitor the injury reports
throughout the week for the rest.

Jonathan Taylor (thumb) underwent surgery last week and will miss the next few weeks, opening the door for Zack Moss to resume his role as Indy's super-sub lead
back.

We'll be updating these RB PPR rankings all week, so check back for the latest player movement.
</item 22>

<item 23>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Jones then rushes for three yards.

7:45 p.m.: Austin Jones picks up just five on the first-down carry, but on the second-down play, Notre Dame's Benjamin Morris is called for defensive holding on
a pass attempt, giving USC the first down up to the 34.

7:44 p.m.: Zachariah Branch returns the kickoff out to the USC 19.

7:39 p.m. Notre Dame scoring play: The Fighting Irish are on the board first. Sam Hartman drops back and fires a pass to a leaping Gi'Bran Payne, who
back-pedals into the end zone for the 4-yard touchdown. Notre Dame 7, USC 0

7:39 p.m.: Back-to-back runs by Audric Estime pick up eight yards to set up a third-and-2.

7:37 p.m.
</item 23>

<item 24>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Jaguars get the bal at their own 44.

9:05 p.m. — Darious Williams bats away a third down pass attempt to Michael Thomas, but Dennis Allen is staying aggressive, keeping the offense out on
fourth-and-three.

9:03 p.m. — An 18-yard completion from Carr to Foster Moreau brings the Saints to their own 48-yard line.

Jaguars 14, Saints 3

8:58 p.m. — Touchdown! Etienne Jr. takes a pitch and races 17 yards down the sideline for the score, his second TD of the game. The running back has found the
end zone six times in his last three games, as Jacksonville extends its lead early in the second quarter.

8:57 p.m. — If the knee is bothering Lawrence, it's hard to tell. The Jaguars QB escapes pressure in the pocket and takes off down field for a run of 26 yards,
the second-longest run of his career.
</item 24>

<item 25>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
7:19 p.m. — Here is a look at the inactives on each side for the game. Demario Davis is notably active for the Saints, giving New Orleans a boost to its
defense, however, both starting tackles are out.

#Jaguars vs. #Saints inactives for Thursday Night Football, Week 7



Trevor Lawrence is officially active. pic.twitter.com/WVbHzkaxpt — FantasyPros (@FantasyProsNFL) October 19, 2023

7:05 p.m. — The Saints have had the Jaguars number historically. In seven matchups between the two franchises, New Orleans owns a record of 5-2 over
Jacksonville, and are currently on a four-game winning streak. The last time these two squads met was in 2019, with the Saints winning a defensive battle 13-9
over the Jaguars.

6:52 p.m.
</item 25>

<item 26>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
That included in the second half when he saw one target and couldn't catch it. He definitely wasn't shadowed by anyone and was almost never double-teamed,
though there were a couple of routes where a safety was in proximity. It could have had more to do with the Texans attacking the middle of the field against the
Falcons' zone coverage.

SAINTS: Have played the fifth-fewest snaps of zone coverage this season and have ignored tendencies some quarterbacks have had through the early portion of the
season. It's just what they like to do. Stud cornerback Marshon Lattimore has not followed receivers much this season, playing 87% of his snaps at right
cornerback (to the left of the quarterback). Their other primary outside corner, Paulson Adebo, has allowed a 50% catch rate on the season with minimal YAC.
</item 26>

<item 27>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Bears

43 Dameon Pierce, Texans vs. Jaguars

44 Royce Freeman, Rams @ Cardinals

45 Jeff Wilson Jr., Dolphins @ Jets

46 Rico Dowdle, Cowboys vs. Commanders

47 Antonio Gibson, Commanders @ Cowboys

48 Miles Sanders, Panthers @ Titans

49 Tyjae Spears, Titans vs. Panthers

50 Clyde Edwards-Helaire, Chiefs @ Raiders

51 Dalvin Cook, Jets vs. Dolphins

52 Zack Moss, Colts vs. Buccaneers

53 Kenneth Gainwell, Eagles vs. Bills

54 Tony Jones Jr., Cardinals vs. Rams

55 Elijah Mitchell, 49ers @ Seahawks

56 Jaleel McLaughlin, Broncos vs. Browns

57 Justice Hill, Ravens @ Chargers

58 Chase Edmonds, Buccaneers @ Colts

59 Boston Scott, Eagles vs.
</item 27>

<item 28>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
The Saints get the ball to start the half, in desperate need of generating anything on offense.

End of first half: Jaguars 17, Saints 6

9:44 p.m. — Carr fumbles the ball, it's recovered by one of his lineman, and that's how the first half ends. A fitting end for the Saints, who could get nothing
going on offense, leaving the field to boos from the New Orleans fans.

Jaguars 17, Saints 6

9:42 p.m. — Field goal! McManus sinks his first attempt of the night, extending the Jaguars lead to 11 with just 32 seconds left in the half. Pederson's
aggression pays off, as the fake punt leads to three points.

9:41 p.m. — Call reversed! After review, the officials deem the ball hit the ground as Lattimore was trying to make the completion, ruling the play an
incomplete pass rather than an interception.
</item 28>

<item 29>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
📸 - The official VAR image, offside! No 2-0! pic.twitter.com/Md6DIzmAVe — 𝐀𝐅𝐂 𝐀𝐉𝐀𝐗 💎 (@TheEuropeanLad) November 6, 2023

Destiny Udogie escapes red card for bad tackle

Tottenham were lucky to remain with 11 players in the 18th minute, as Destiny Udogie went in with a horrible two-footed tackle on Raheem Sterling out wide.

Udogie would see yellow initially from Michael Oliver, but there was a subsequent VAR check to review for a possible red card, and for good reason. Udogie's
tackle was extremely dangerous, as he lunged in with a leg-breaker.

Ultimately, the Tottenham defender would escape without further punishment for one reason: he missed.
</item 29>

<item 30>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
With it being fourth down, McManus comes out for a field goal.

9:38 p.m. — Interception! Marcus Lattimore comes up with a massive play for the Saints, picking off Lawrence down inside the 10-yard line with just 34 seconds
to go in the half. Lawrence was looking for Agnew, but Lattimore dove in front of the receiver for the pick. The officials are going to review to see if
Lattimore maintained possession, otherwise it may be an incomplete pass.

9:36 p.m. — Fake punt! Not so fast! Pederson dips into bag of tricks and calls for the fake punt. Logan Cooke connects with Tim Jones for a 17-yard gain, and
the Jaguars keep possession. That took some stones on Pederson's part, but it pays off, giving Lawrence and the offense a chance to find the end zone before the
end of the half.

9:35 p.m.
</item 30>

<item 31>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
We'll be updating these standard RB rankings all week, so check back for the latest player movement.

Fantasy RB Rankings Week 12: Who to start, sit at running back

Rankings based on standard, non-PPR scoring

Rank Player

1 Christian McCaffrey, 49ers @ Seahawks

2 Austin Ekeler, Chargers vs. Ravens

3 Saquon Barkley, Giants vs. Patriots

4 David Montgomery, Lions vs. Packers

5 Jahmyr Gibbs, Lions vs. Packers

6 Tony Pollard, Cowboys vs. Commanders

7 Raheem Mostert, Dolphins @ Jets

8 Travis Etienne, Jaguars @ Texans

9 Josh Jacobs, Raiders vs. Chiefs

10 Breece Hall, Jets vs.
</item 31>

<item 32>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Chiefs

31 Diontae Johnson, Steelers vs. Cardinals

32 Tee Higgins, Bengals @ Jaguars

33 George Pickens, Steelers vs. Cardinals

34 Jerry Jeudy, Broncos @ Texans

35 Tyler Lockett, Seahawks @ Cowboys

36 Drake London, Falcons @ Jets

37 Noah Brown, Texans vs. Broncos

38 Josh Downs, Colts @ Titans

39 Brandin Cooks, Cowboys vs. Seahawks

40 DeVante Parker, Patriots vs. Chargers

41 Jahan Dotson, Commanders vs. Dolphins

42 Jayden Reed, Packers vs. Chiefs

43 Amari Cooper, Browns @ Rams

44 Jaxon Smith-Njigba, Seahawks @ Cowboys

45 Curtis Samuel, Commanders vs. Dolphins

46 Elijah Moore, Browns @ Rams

47 Rondale Moore, Cardinals @ Steelers

48 Tyler Boyd, Bengals vs. Jaguars

49 Robert Woods, Texans vs.
</item 32>

<item 33>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
8:55 p.m. — The Jaguars bring out a little razzle dazzle. Kirk takes a handoff, tosses it back to Lawrence and the QB finds Agnew for nine yards.

End of the first quarter: Jaguars 7, Saints 3

8:52 p.m. — Lawrence connects with Kirk for nine yards on third-and-three, and that's how the first quarter ends.

Jaguars 7, Saints 3

8:47 p.m. — Field goal! Grupe knocks down the 23-yard chip shot, and New Orleans is on the board with 1:26 left in the first quarter.

8:46 p.m. — Despite the excellent field position, the Saints cannot convert six yards out and instead have to settle for three points.

8:44 p.m. — A Kamara completion goes for seven yards, and the Saints have first-and-goal at the Jaguars six-yard line.

8:40 p.m. — Fumble!
</item 33>

<item 34>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
A MASSIVE stop for the Saints defense on 4th and inches 😱#JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/hkRxyrs29q — NFL (@NFL) October 20, 2023

10:53 p.m. — Etienne Jr. gets three straight runs, but on third down, he is tackled inches short of a first down. Pederson is electing to keep the offense out
there.

10:50 p.m. — The Saints can't catch a break. The defense stops the Jaguars on third down, but Paulson Adebo is called for pass interference, giving Jacksonville
the automatic first down. The pass looked high, so Adebo felt it was uncatchable, but the officials disagree.

10:47 p.m. — After a promising last drive, Carr and Co. get nothing generated and the drive ends in a three-and-out.
</item 34>

<item 35>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
“Certain things [here] are different,” shrugs Ten Hag when asked why the No 1 is taking time to settle in England. “OK it is 11-v-11, and it is about attacking,
defending, transition. But there is more: the approach to the game, the speed of the game, the intensity. The varieties in styles. So there is absolutely a
difference and players need to adjust, need time to do so.”

Last season’s derby at Old Trafford ended in a 2-1 win for United. Bruno Fernandes’s equaliser was controversial with Marcus Rashford offside but not so the
goal was chalked off as he had not touched the ball. So far this term the captain has scored two goals in 12 United appearances and Ten Hag has no doubt he can
be a major factor in Sunday’s showdown.

“If he does [score] again, I’ll be happy,” the manager says. “Bruno is an [effective] player when we have a lot of the ball.
</item 35>

<item 36>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Patriots

22 Jerome Ford, Browns vs. Jaguars

23 Alexander Mattison, Vikings @ Raiders

24 Najee Harris, Steelers vs. Patriots

25 Ezekiel Elliott, Patriots @ Steelers

26 Gus Edwards, Ravens vs. Rams

27 James Cook, Bills @ Chiefs

28 Zack Moss, Colts @ Bengals

29 Keaton Mitchell, Ravens vs. Rams

30 AJ Dillon, Packers @ Giants

31 Dameon Pierce, Texans @ Jets

32 Aaron Jones, Packers @ Giants

33 Clyde Edwards-Helaire, Chiefs vs. BIlls

34 Jerick McKinnon, Chiefs vs. Bills

35 Roschon Johnson, Bears vs. Lions

36 Tyjae Spears, Titans @ Dolphins

37 Kareem Hunt, Browns vs. Jaguars

38 Tyler Allgeier, Falcons vs. Buccaneers

39 Chuba Hubbard, Panthers @ Saints

40 D'Onta Foreman, Bears vs.
</item 36>

<item 37>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 37>

<item 38>
Jaguars vs. Saints live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-10-19T22:00:04+00:00)
Foye Oluokun makes a house call off the deflection ‼️ #JAXvsNO on Prime Video

Also available on #NFLPlus https://t.co/89nUeCngbn pic.twitter.com/6dwZB25nxD — NFL (@NFL) October 20, 2023

10:12 p.m. — An interesting play call for the Jaguars on third down just now. Needing six yards at their own 29, the call from the sidelines is a draw, and
Etienne Jr. comes up less than a yard short of a first down. Pederson elects not to go for it, and the Jaguars will punt away. Jacksonville is playing a
dangerous game, letting New Orleans stick around.

Jaguars 17, Saints 9

10:06 p.m. — Field goal! Grupes improves to three of four on the night, booting a 42-yarder.
</item 38>

<item 39>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea were given a penalty and Tottenham went down to 10 men. #TOTCHE pic.twitter.com/sOzTrxgBzm — NBC Sports Soccer (@NBCSportsSoccer) November 6, 2023

Watch in UK:

"AMID FRENZY AND FURY!" 🤯



Cole Palmer levels for Chelsea as Cristian Romero sees red! 🟥 pic.twitter.com/1oULwk1uOP — Sky Sports Premier League (@SkySportsPL) November 6, 2023

Nicolas Jackson goal disallowed for offside

Chelsea would see a third goal of the half disallowed as Nicolas Jackson put the ball in the net on 37 minutes but Raheem Sterling was offside in the buildup
just past the midfield stripe. There's very little argument to be had here, and the game played on.

While it was a decision that featured little, if any, controversy, it added to the mayhem of the half and contributed to the game's overall narrative.
</item 39>

<item 40>
Fantasy Football RB PPR Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:09:00+00:00)
Eagles

15 Kyren Williams, Rams @ Ravens

16 Joe Mixon, Bengals vs. Colts

17 Javonte Williams, Broncos @ Chargers

18 Derrick Henry, Titans @ Dolphins

19 D'Andre Swift, Eagles @ Cowboys

20 Jaylen Warren, Steelers vs. Patriots

21 Alexander Mattison, Vikings @ Raiders

22 Jerome Ford, Browns vs. Jaguars

23 Kenneth Walker III, Seahawks

24 Najee Harris, Steelers vs. Patriots

25 James Cook, Bills @ Chiefs

26 Zack Moss, Colts @ Bengals

27 Keaton Mitchell, Ravens vs. Rams

28 AJ Dillon, Packers @ Giants

29 Ezekiel Elliott, Patriots @ Steelers

30 Aaron Jones, Packers @ Giants

31 Jerick McKinnon, Chiefs @ Bills

32 Tyjae Spears, Titans @ Dolphins

33 Gus Edwards, Ravens vs. Rams

34 Dameon Pierce, Texans @ Jets

35 Roschon Johnson, Bears vs.
</item 40>

<item 41>
Fantasy Football RB Rankings Week 12: Who to start, best sleepers at running back (Sporting News, 2023-11-21T21:33:00+00:00)
Chiefs

10 Breece Hall, Jets vs. Dolphins

11 Rhamondre Stevenson, Patriots @ Giants

12 Alvin Kamara, Saints @ Falcons

13 Isiah Pacheco, Chiefs @ Raiders

14 Brian Robinson Jr., Commanders @ Cowboys

15 Bijan Robinson, Falcons vs. Saints

16 Jonathan Taylor, Colts vs. Buccaneers

17 James Conner, Cardinals vs. Rams

18 D'Andre Swift, Eagles vs. Bills

19 Joe Mixon, Bengals vs. Steelers

20 Derrick Henry, Titans vs. Panthers

21 Rachaad White, Buccaneers @ Colts

22 Kyren Williams, Rams @ Cardinals

23 Alexander Mattison, Vikings vs. Bears

24 Gus Edwards, Ravens @ Chargers

25 Zach Charbonnet, Seahawks vs. 49ers

26 Javonte Williams, Broncos vs.
</item 41>

<item 42>
Chiefs vs. Packers live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-12-03T23:00:04+00:00)
Should've been a pass interference. It wasn't, though. And now, Kansas City could be on the brink of losing.

11:22 p.m.: Whole lot of laundry left back on the field. Looked like Rashee Rice may have fumbled the rock while scampering down the field. However, he was
ruled down with contact. At which point Pacheco threw a punch at Nixon, prompting an ejection. Nice...

11:18 p.m.: Referees make a baffling unnecessary roughness call on Jonathan Owens, gifting the Chiefs an extra 20 yards. That could prove vital.

11:14 p.m.: FIELD GOAL! And it's good! Right down the middle! What a kick by Carlson. Packers lead grows back to eight.

Packers 27, Chiefs 19

11:12 p.m.
</item 42>

<item 43>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
Referees once again took the headlines on the opening matchday of the 2023/24 Premier League season following an incorrect VAR decision in Manchester United's
fixture against Wolves.

Gary O'Neil's side were denied a late penalty after a foul from Andre Onana on Sasa Kalajdzic. Despite a long VAR check, Wolves were not given the spot-kick in
injury time and lost the match 1-0.

Fans watching the game were in disbelief when the call was made, and similar incidents have happened since, including against United. Bruno Fernandes said he
would wait for an apology — one that never arrived — after Cristian Romero was not punished for handball in the Red Devils' 2-0 loss to Tottenham, and plenty of
onlookers debated the penalty won by Marcus Rashford in United's subsequent comeback win at home to Nottingham Forest.
</item 43>

<item 44>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
German national team squad for USA, Mexico friendlies

Pos Player Club Caps Goals GK Oliver Baumann Hoffenheim 0 0 GK Bernd Leno Fulham (ENG) 9 0 GK Marc-Andre ter Stegen Barcelona (SPA) 36 0 GK Kevin Trapp
Eintracht Frankfurt 7 0 DEF Robin Gosens Union Berlin 18 2 DEF Mats Hummels Borussia Dortmund 76 5 DEF David Raum RB Leipzig 18 0 DEF Antonio Rudiger Real
Madrid 62 2 DEF Niklas Sule Borussia Dortmund 47 1 DEF Jonathan Tah Bayer Leverkusen 17 0 DEF Malick Thiaw AC Milan (ITA) 2 0 MID Robert Andrich Bayer
Leverkusen 0 0 MID Julian Brandt Borussia Dortmund 44 3 MID Chris Fuhrich VfB Stuttgart 0 0 MID Leon Goretzka Bayern Munich 53 14 MID Pascal Gross Brighton
(ENG) 2 0 MID Ilkay Gundogan Barcelona
</item 44>

<item 45>
Fantasy Football WR PPR Rankings Week 13: Who to start, best sleepers at wide receiver (Sporting News, 2023-11-29T20:27:00+00:00)
Jaguars

49 Robert Woods, Texans vs. Broncos

50 Jonathan Mingo, Panthers @ Buccaneers

51 Jameson Williams, Lions @ Saints

52 Zay Jones, Jaguars vs. Bengals

53 Tutu Atwell, Rams vs. Browns

54 Greg Dortch, Cardinals @ Steelers

55 Jalen Guyton, Chargers @ Patriots

56 Lynn Bowden Jr., Saints vs. Lions

57 Quentin Johnston, Chargers @ Patriots

58 Justin Watson, Chiefs @ Packers

59 Treylon Burks, Titans vs. Colts

60 Josh Reynolds, Lions @ Saints

61 Keith Kirkwood, Saints vs. Lions

62 Cedric Tillman, Browns @ Rams

63 Trey Palmer, Buccaneers vs. Panthers

64 A.T. Perry, Saints vs. Lions

65 Michael Gallup, Cowboys vs. Seahawks

66 JuJu Smith-Schuster, Patriots vs.
</item 45>

<item 46>
Fantasy Football RB Rankings Week 14: Who to start, best sleepers at running back (Sporting News, 2023-12-07T22:07:00+00:00)
Titans

6 De'Von Achane, Dolphins vs. Titans

7 Breece Hall, Jets vs. Texans

8 Jahmyr Gibbs, Lions @ Bears

9 Alvin Kamara, Saints vs. Panthers

10 Saquon Barkley, Giants vs. Packers

11 Tony Pollard, Cowboys vs. Eagles

12 Bijan Robinson, Falcons vs. Buccaneers

13 Derrick Henry, Titans @ Dolphins

14 Kyren Williams, Rams @ Ravens

15 Josh Jacobs, Raiders vs. VIkings

16 Rachaad White, Buccaneers @ Falcons

17 Joe Mixon, Bengals vs. Colts

18 D'Andre Swift, Eagles @ Cowboys

19 Javonte Williams, Broncos @ Chargers

20 Kenneth Walker III, Seahawks @ 49ers

21 Jaylen Warren, Steelers vs. Patriots

22 Jerome Ford, Browns vs.
</item 46>

<item 47>
Fantasy Football WR PPR Rankings Week 14: Who to start, best sleepers at wide receiver (Sporting News, 2023-12-07T22:11:00+00:00)
Bills

33 Tee Higgins, Bengals vs. Colts

34 Jerry Jeudy, Broncos @ Chargers

35 Brandin Cooks, Cowboys vs. Eagles

36 Diontae Johnson, Steelers vs. Patriots

37 Elijah Moore, Browns vs. Jaguars

38 Adam Thielen, Panthers @ Saints

39 Tyler Lockett, Seahawks @ 49ers

40 Josh Downs, Colts @ Bengals

41 George Pickens, Steelers vs. Patriots

42 Jaxon Smith-Njigba, Seahawks @ 49ers

43 Drake London, Falcons vs. Buccaneers

44 Zay Jones, Jaguars @ Browns

45 Jordan Addison, Vikings @ Raiders

46 Jayden Reed, Packers @ Giants

47 Robert Woods, Texans @ Jets

48 Gabe Davis, Bills @ Chiefs

49 Tyler Boyd, Bengals vs. Colts

50 Odell Beckham Jr., Ravens vs.
</item 47>

<item 48>
Tottenham’s Unbeaten Run Ends With 4-1 Home Loss to Chelsea (Sport Grill, 2023-11-06T22:18:35+00:00)
Sterling meanwhile scored for Chelsea amidst that incident seconds later but his goal was ruled out for handball, after his first shot rebounded off Porro onto
his right arm before he put the ball away beyond Vicario.

Sterling though had found himself the subject of a reckless tackle from Udogie two minutes earlier, with the Italian getting away with a yellow card.

Fernandez and Thiago Silva then saw shots go wide for Chelsea but tensions soon hit boiling point in the 28th minute, as Moises Caicedo had an equalising goal
disallowd due to Jackson interfering with play as the Colombian delivered his shot upon goal.

Romero meanwhile clipped Fernandez inside the box with a high-footed challenge which sent his compatriot to ground, and resulted in a red card for the Spus
defender following a lengthy VAR review and referee – Michael Oliver awarded Chelsea a penalty.
</item 48>

<item 49>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
By rule, any contact by the ball with the arm or hand of an attacking player is an automatic foul, regardless of arm position, intent, or any other factor.
Thus, the goal was disallowed.

Correct decision to rule out Sterling's goal? pic.twitter.com/VKnrNC0Y0K — Football Tweet ⚽ (@Football__Tweet) November 6, 2023

Cristian Romero sent off on VAR review, Chelsea awarded penalty

In what was easily the defining moment of the match, Chelsea were ultimately awarded a penalty after a wild passage of play in the 31st minute where they
initially put the ball in the back of the net. The goal was ruled out, but a penalty was eventually given along with the first red card.

The ball pinged around the Tottenham penalty area wildly with Spurs unable to clear after blocking multiple efforts, until Moises Caicedo finally buried a
long-distance effort with a low finish inside the left post.
</item 49>

<item 50>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Despite initially appearing to count, the offside flag was raised extremely late, with the assistant referee determining, after a moment to think, that Nicolas
Jackson was interfering with play from an offside position.

Yet that was just the beginning of the saga. With the goal disallowed, a VAR review began for a penalty as Cristian Romero swung wildly into the shins of Raheem
Sterling. While he got the ball with his tackle, he followed through with extreme force straight onto both of Sterling's legs, and referee Michael Oliver was
sent to the monitor.

After a few looks, Oliver produced a straight red card for Romero's tackle and awarded Chelsea a penalty, which Cole Palmer dispatched to even the scoreline at
1-1.

Watch in USA:

After Chelsea had a goal from Moises Caicedo disallowed due to offside, Cristian Romero was given a red card following a challenge on Enzo Fernandez.
</item 50>
=== END ITEM id=945ab2bfb8be8fcd ===
