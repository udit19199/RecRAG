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

=== ITEM id=a0a8a241d42359b7 ===
Gold sentences and facts:
Sentence 0: The Buckeyes settled for a 52-yard field goal late in the first half, which Jayden Fielding missed wide left.
  Fact 0.0: The Buckeyes settled for a 52-yard field goal late in the first half.
  Fact 0.1: Jayden Fielding missed the Buckeyes' 52-yard field goal wide left.
Sentence 1: His 31-yard field goal is good, and the Buffs take the first lead of the game on their first drive.
  Fact 1.0: A 31-yard field goal is good.
  Fact 1.1: The Buffs take the first lead of the game on their first drive.

Retrieved items:
<item 1>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Who do you want lining up the potential winning kick in a Super Bowl? It’s an interesting question in a season that has seen Moody and Saints rookie Blake Grupe
miss game-winning tries, but the data could be on the 49ers’ side.

FGA Dist Rookies Veterans <33 Yds 97% [31-32] 94% [330-351] 34-44 Yds 75% [21-28] 82% [230-279] 45-50 Yds 78% [7-9] 73% [121-165] 51-55 Yds 100% [8-8] 59%
[33-56] 56+ Yds 0% [0-1] 55% [6-11] Totals 86% [67-78] 84% [720-862]

The table above shows field-goal make rates in the postseason since 2000 for rookie kickers vs. veterans.
</item 1>

<item 2>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
Collin Schlee, who came in for Garbers, is interception by Hunter. Colorado takes over at its own 41-yard line with just over six minutes left in the half.

8:40 p.m. FUMBLE – The second turnover of the night goes to the Buffs again! Steele runs for 18-yards but lets go of the ball on the tackle. Carter Stoutmire
recovers it for the possession.

Shilo Sanders' HUGE hit forces the fumble 💪 pic.twitter.com/UaSXN4nl1q — Pac-12 Conference (@pac12) October 29, 2023

Colorado 6, UCLA 7

8:29 p.m. TOUCHDOWN – UCLA takes the lead! Garbers finds Carson Steele on a three-yard pass to put the Bruins on the board. They now lead 7-6 with 14:20 on the
clock in the second quarter.

GUTSY.
</item 2>

<item 3>
Patriots vs. Broncos live score, updates, highlights from NFL Sunday night football game (Sporting News, 2023-12-24T23:00:03+00:00)
: Elliott takes it up the middle to the Denver 28

Broncos 7, Patriots 3

09:35 p.m.: Lutz's 57-yard field goal attempt is no good for the Broncos as it comes up short. That ends a first half filled with missed opportunities for both
teams in what's been a low-scoring affair to this point.

09:30 p.m.: Ryland's field goal try from 47 yards is no good as it sails wide right.

09:25 p.m.: Broncos wide receiver Courtland Sutton was evaluated for a possible concussion. The team officially announces it as him being evaluated for a
"possible head injury."

09:12 p.m.: McLaughlin takes it to the Denver 37 for a gain of 7 yards as the Patriots look to get within range to score the second time of the evening.

8:54 p.m.: The Patriots put their first points on the board with a 33-yard field goal from Chad Ryland.
</item 3>

<item 4>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
Can the Buffaloes finally connect for a touchdown before its too late?

UCLA adds on another 💪@UCLAFootball makes it 21-9 in the 4th quarter vs Colorado pic.twitter.com/6Eu9gn6kgn — FOX College Football (@CFBONFOX) October 29, 2023

End of third quarter: Colorado 9, UCLA 14

10:20 p.m. – What a catch for the Bruin! After review, Garbers pass to Loya is ruled complete.

Colorado 9, UCLA 14

10:06 p.m. FIELD GOAL – Mata nails a 34-yard field goal to lessen Colorado's deficit to five. Four minutes remain in the third quarter.

10:03 p.m. – Sacked! Sanders is taken down by Laiatu Latu, who has multiple tonight. UCLA records its sixth sack of the night with the latest.
</item 4>

<item 5>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
It didn't help that the Colorado running game was absent in the second half. Sanders handed the ball off only four times through the final two quarters, with
the first one coming halfway into the final frame; the Buffaloes scored their only touchdown on that drive. They finished with 38 rushing yards, the lowest in a
game this season.

Safety Shilo Sanders missed much of the game after being ejected late in the first half for targeting, but Travis Hunter shined in his second game back on the
field after injury. He recorded the game's two picks.

Colorado's quest for bowl eligibility continues after dropping to 4-4. Two of the Buffs' final four opponents -- Oregon State and Utah, are ranked.

MORE: Watch Colorado vs. UCLA live with Fubo (free trial)

The Sporting News tracked highlights and updates from the Colorado-UCLA game.

Colorado vs.
</item 5>

<item 6>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
You just might not have a better option than Fields.

LAST WEEK: Posted his first-ever game with four passing touchdowns and over 300 yards against a Broncos defense that was devoid of a serious pass rush or pass
coverage skills through the first three quarters. By the fourth quarter the Broncos were generating heavy pressure and Fields finished 5 of 11 for 50 yards and
no touchdowns with two turnovers.

FILM: For three quarters Fields looked terrific firing downfield from clean pockets with plenty of great reads and accurate throws along with a play or two
where he manipulated defenders with the threat of him running only to throw over their heads, including on Kmet's short touchdown. His off-target rate was
literally 0.0%. But by the fourth only some plays were fine -- on others he either was pressured, threw off his back foot, threw with too much velocity or
wasn't on the same page as his target.
</item 6>

<item 7>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
Marvin Harrison Jr. had five catches for 118 yards and a TD, but Michigan ran seven minutes off the clock after that with a field goal. That will be the other
point of criticism for Day and defensive coordinator Jim Knowles.

MORE: Will Texas A&M pursue Ryan Day?

Ohio State had one minute to score in the end, but Michigan safety Rod Moore, a Clayton, Ohio, product, came up with the game-sealing interception in yet
another recurring theme from the 1990s.

The Wolverines aren't just winning this game now. They expect to win this game. Just like last year, McCarthy and Corum took turns repeating the famous Kobe
Bryant mantra in the post-game press conference.

"The job is not finished," McCarthy said. "We've been here before."

"We've been going through things all year, so we know how to stick together and play for each other and always have our brother's back," Corum said.
</item 7>

<item 8>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
FC Cincinnati are otherwise light on availability concerns, with only a leg injury for Arquimides Ordonez and a long-term injury to young midfielder Stiven
Jimenez to worry about.

Talisman forward Luciano Acosta was partially rested midweek, coming off the bench to score the team's only goal against the Red Bulls in 32 minutes of play, so
he is ready to go as he chases the league's Golden Boot award. Also rested midweek was Alvaro Barreal who leads the team in minutes and also logged just 32 of
them on Wednesday.

FC Cincinnati starting lineup (5-3-2): Celentano (GK) — Arias, Hagglund, Miazga, Murphy, Barreal — Nwobodo, Acosta, Moreno — Vazquez, Santos.

FC Cincinnati subs (9): Kann (GK), Kubo, Mosquera, Angulo, Badji, Pinto, Halsey, Valenzuela, Boupendza.
</item 8>

<item 9>
Bears vs. Panthers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-11-09T23:04:33+00:00)
End of first half: Panthers 10, Bears 9

9:40 p.m. FIELD GOAL — In a game that might be lucky to see an offensive touchdown, the Bears deserve some credit for that drive to work their way into field
goal range. They trail 10-9 at the half.

9:39 p.m. — Bagent narrowly avoids a sack and actually runs for positive yardage to move Santos' attempt closer. Chicago is down to three seconds, so here comes
Santos.

9:38 p.m. — A perfectly executed play to get the ball to Cole Kmet, who picks up the first down and then some but still gets out of bounds to stop the clock.
The Bears are in field goal range.
</item 9>

<item 10>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Officially the fourth time they've hit the woodwork, although this one wasn't quite as dramatic.

89th min: Lionel Messi draws a very contentious foul by Yuya Kubo whose tackle from behind looked clean but draws a whistle regardless. Messi's delivery from a
deep central position is floated in and headed out by Matt Miazga for a corner.

The ensuing set-piece is played short and eventually comes to Messi whose deep delivery is seeking the far corner but nervously tapped wide by Roman Celentano.
Eventually, a foul by Messi ends the chance and leaves Santiago Arias rolling around on the ground.

88th min: Two more changes for FC Cincinnati as Dominique Badji enters for Luciano Acosta, whose night is done a few minutes early despite trailing by a goal in
the Golden Boot race. Malik Pinto also comes on for Brandon Vazquez.
</item 10>

<item 11>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
9:21 p.m.: Joshua Dobbs and center Garrett Bradbury have had a few bad exchanges when the newly acquired QB is under center. Dobbs just fumbled his second snap
of the game but has recovered both of them.

Vikings 10, Broncos 6

9:18 p.m.: FIELD GOAL — Will Lutz gets another 31-yarder to go for the Broncos. Russell Wilson found Jerry Jeudy for a five-yard gain on 3rd & 7, coming just
short of the line to gain. Head coach Sean Payton elected to kick the field goal instead of going for it on Minnesota's 12-yard line.

9:14 p.m.: Russell Wilson and Courtland Sutton connect on a 33-yard pitch and catch to give the Broncos their first big play of the game! Denver is in the red
zone for the first time tonight.

Vikings 10, Broncos 3

9:08 p.m.
</item 11>

<item 12>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
10:01 p.m.: The Vikings are moving the chains. They've picked up two first downs in five plays, gaining 43 yards in the process. Alexander Mattison picked up 23
yards on the ground, and Joshua Dobbs and Jordan Addison connected on an 18-yard pass to pick up the bulk of the yardage.

9:56 p.m.: A holding penalty derailed the Broncos' drive as they came up way short on a 3rd & 20 attempt. Minnesota will take over from its own 31 after a
19-yard punt return from Brandon Powell.

9:54 p.m.: Denver receives to start the second half and we're back in action.

End of first half: Vikings 10, Broncos 9

9:38 p.m.: FIELD GOAL — Will Lutz from 52 yards... it's good! The Broncos kicker steps up to bury a long field goal as the first half comes to a close.
</item 12>

<item 13>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
Colorado needed a bounce back win and got one. Meanwhile Arizona State kept on struggling, falling to 1-5.

MORE: Watch Colorado vs. Arizona State live with Fubo (free trial)

The Sporting News tracked updates and highlights from college football's Week 6 game between Colorado and Arizona State.

Colorado vs. Arizona State score

Q1 Q2 Q3 Q4 Final Colorado 7 7 0 13 27 Arizona State 7 10 0 7 24

Colorado vs. Arizona State results, highlights from Week 6 game

FINAL: Colorado 27, Arizona State 24

Colorado 27, Arizona State 24

10:17 p.m. FIELD GOAL – Absolutely clutch. Mata makes a 43-yard field goal look easy to give Colorado the lead with 12 seconds on the clock.

10:14 p.m. – Bullseye! Sanders finds Antonio on a 43-yard pass. Colorado takes over on the ASU 25.
</item 13>

<item 14>
Chicago Fire vs Inter Miami live score, result, updates, highlights from Lionel Messi in MLS match (Sporting News, 2023-10-04T23:33:00+00:00)
That was nearly a big chance for the hosts.

Kamal Miller has been exceptional so far tonight.#InterMiamiCF — Alex Windley (@aaw_1998) October 5, 2023

23rd min: Chance, Inter Miami! Noah Allen nearly produces the vertical ball of the century, slicing up the Fire defense to find DeAndre Yedlin streaking at the
far post, and while the American international slides to keep the ball in play, which Chris Brady spills, Josef Martinez can't quite reach the loose ball before
it's cleared. They were so close to slamming that home!

21st min: The Fire nearly create another chance, with two players combining down the left to beat DeAndre, but the cross to the feet of a leaping Fabian Herbers
is put wide of the post. The German attempted a leaping karate kick but couldn't get the contact right.

15th min: Chance, Chicago Fire! HOW DID THE FIRE NOT SCORE?!?
</item 14>

<item 15>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
The QB keeps it for 16 yards and a touchdown. Less than a minute is left until halftime.

8:09 p.m. – Sanders finds Jimmy Horn Jr. for 24 yards. Colorado is within striking distance, the ASU 39, with only two minutes left.

8:06 p.m. – ASU's head coach Kenny Dillingham could not be more unhappy with the referees, who ruled Bourguet's run just short of a first down. It's fourth down
for the Sun Devils.

Colorado 7, Arizona State 14

7:48 p.m. TOUCHDOWN – Cam Skattebo pushes through the huddle for the score! It's his fifth rushing touchdown of the season. ASU now leads 14-7 with 6:38 left in
the half.

7:45 p.m. – Andre Johnson reaches over the pylon with one hand, but the ball is knocked out. The play is being reviewed for a touchdown.
</item 15>

<item 16>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
UCLA records its sixth sack of the night with the latest.

Colorado 6, UCLA 14

9:40 p.m. TOUCHDOWN – Bruins bouncing back quick after halftime! Garbers finds Logan Loya and Moliki Matavao on two plays, and UCLA has another touchdown on the
board.

Halftime: Colorado 6, UCLA 7

9:15 p.m. FUMBLE – Turnover No. 4 for the Bruins. Steele fumbles on his run again, and it's recovered by Cam'Ron Silmon-Craig in Colorado territory. While the
Buffaloes have prevented more points UCLA, they've only scored three off turnovers. Twenty seconds remain in the half.

The ball pops out and @CUBuffsFootball has it! 🦬🔒 pic.twitter.com/tV7FH3moiu — FOX College Football (@CFBONFOX) October 29, 2023

9:07 p.m. – UCLA misses the field goal!
</item 16>

<item 17>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Will Harbaugh be on the field before the end of the regular season? The Big Ten made a Friday ruling that will prohibit Harbaugh from being on the field for the
final three regular-season games as a result of the in-person scouting and sign-stealing scandal that led to the resignation of staffer Conor Stallions. ESPN
reported there will be a temporary restraining order hearing on Nov. 17 that will answer that question.

On the field, Michigan answered the question about its College Football Playoff. Sort of. The Wolverines proved they could beat Penn State (8-2, 5-2) in a
20-yard box. Neither team completed a pass of 20 yards or more. Michigan trailed 3-0 after the first quarter. The Wolverines had eight carries for 10 yards, and
Penn State's Abdul Carter set the tone with a jarring hit on Blake Corum that nearly resulted in a fumble.

Michigan took control with the running game.
</item 17>

<item 18>
Bears vs. Panthers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-11-09T23:04:33+00:00)
Former Bears kicker Eddy Pineiro drills the field goal, so Carolina still adds to its lead.

End of first quarter: Panthers 7, Bears 3

8:50 p.m. — Young throws downfield and hits Mike Strachan for a 44-yard gain. Mike Strachan? Mike Strachan. The Panthers are suddenly in business in Bears
territory.

Mike Strachan's first catch as a Panther goes for 45 yards!#CARvsCHI on Prime Video

Also available on #NFLPlus pic.twitter.com/15stE4IGAz — NFL (@NFL) November 10, 2023

Panthers 7, Bears 3

8:45 p.m. — Santos drills it anyway! A 54-yard kick. The Bears cut the deficit to 7-3.

8:44 p.m.
</item 18>

<item 19>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
Vikings 10, Broncos 3

9:08 p.m.: FIELD GOAL — Greg Joseph drills a 34-yarder to give the Vikings a 10-3 lead with 8:09 to play in the half. The Vikings' offense stalled out in the
red zone as Joshua Dobbs was sacked for an 11-yard loss on 3rd & Goal.

9:06 p.m.: Joshua Dobbs has some magic in him. In a cloud of smoke in the pocket, Dobbs found TE TJ Hockenson on a 29-yard gain to pick up a first down on 3rd &
2. The big play brings the Vikings into the red zone.

9:00 p.m.: Another three-and-out for Russell Wilson and the Broncos. On 3rd & 3, Wilson was under heavy pressure and threw the ball away as he was nearly
brought down for a sack.
</item 19>

<item 20>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
GUTSY.



After two QB scrambles, Ethan Garbers finds Carson Steele for the wide-open TD 🙌



UCLA 7, Colorado 6

14:19 – 2nd quarter



📺: ABC

📲: https://t.co/rTM1Y5TWC9#GoBruins pic.twitter.com/4ZzaQVuu1P — UCLA Football (@UCLAFootball) October 29, 2023

End of first quarter: Colorado 6, UCLA 0

8:22 p.m. – Garbers is sacked! Jordan Domineck takes down the Bruin to force 4th &11. But UCLA goes for it, and Garbers finds the first down himself on a
13-yard run.

Colorado 6, UCLA 0

8:05 p.m. – Colorado settles for a field goal again, this time for a 39-yarder.
</item 20>

<item 21>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
Colorado vs. UCLA score

Q1 Q2 Q3 Q4 F Colorado 6 0 3 7 16 UCLA 0 7 7 14 28

Colorado vs. UCLA results, highlights from Week 9 game

Final: Colorado 16, UCLA 28

Colorado 16, UCLA 28

10:58 p.m. TOUCHDOWN – The Buffaloes aren't going down without a fight. Sanders gets his first touchdown of the night, finding Jimmy Horn Jr. in the end zone on
an 18-yard toss. Colorado attempts an onside kick with only two-and-a-half minutes left, but the Bruins recover it.

Colorado 9, UCLA 28

10:45 p.m. TOUCHDOWN – Collin Schlee finds the end zone! His seven-yard run helps add seven points for the Bruins, who lead 28-9 with six minutes left in the
game.
</item 21>

<item 22>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
– Colorado settles for a field goal again, this time for a 39-yarder. It leads UCLA 6-0 with 7:44 remaining in the first quarter.

7:59 p.m. INTERCEPTION – Welcome to Hollywood, Travis Hunter! The two-way star picks off Ethan Garbers at the Bruins' 36-yard line. After review, the
interception stands, and it's Buffalo ball. Colorado defense with a statement play early on.

WHAT A PICK BY TRAVIS HUNTER 🔥@CUBuffsFootball pic.twitter.com/3i9twSG1uq — FOX College Football (@CFBONFOX) October 29, 2023

Colorado 3, UCLA 0

7:54 p.m. FIELD GOAL – Sanders can't find the end zone, but Alejandro Mata finds space between the uprights. His 31-yard field goal is good, and the Buffs take
the first lead of the game on their first drive.

7:52 p.m.
</item 22>

<item 23>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
It will continue at least into the Big Ten championship game against No. 17 Iowa. You know that off-the-field story by now. That is the one where this team
continues to overcome obstacles – self-inflicted and otherwise. The on-field story is a withering march through the Big Ten toward a third straight College
Football Playoff berth.

It could have ended with Ohio State. Jim Harbaugh's three-game suspension from the Big Ten as a result of the illegal in-person scouting and sign-stealing
operation dominated headlines more than the Wolverines dominated opponents in the second half of the season. Ohio State had not lost three in a row to Michigan
since 1995-97.

The Buckeyes were due, right?

Michigan acting coach Sherrone Moore had other plans. He beat Ohio State coach Ryan Day. Cornerback Will Johnson set the tone by intercepting Ohio State
quarterback Kyle McCord with 7:32 left in the first quarter.
</item 23>

<item 24>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
veterans. The numbers stack up pretty evenly across various distance cutoffs. Based on these numbers, there’s no statistical indication rookies are less
effective in the postseason.

“Playoff teams have a different aura, different feel in the locker room,” a veteran evaluator said. “Percentages are one thing, but who is the guy who trots out
there to try the game-winner? It’s a different pressure shooting free throws up by 20, down by 20, than in that type of situation.”

Advertisement

Fans might recall rookie kickers missing playoff kicks: Rodrigo Blankenship with the Colts in 2020, Harrison Butker with the Chiefs in 2017, Nate Kaeding with
the Chargers in 2005. But the NFL has seen plenty of rookies kick effectively in the postseason as well. Evan McPherson made all 14 postseason tries with the
2021 Super Bowl Bengals. The 2017 Eagles won a Super Bowl with rookie Jake Elliott performing well.
</item 24>

<item 25>
Jets vs. Raiders live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-12T23:30:03+00:00)
But O'Connell way overthrows Adams, and the Raiders have to settle for the 40-yard field goal to tie the game with 2:36 left in the third quarter. Adams was
furious there wasn't a penalty. All kicks so far tonight. Jets 9, Raiders 9

10:27 p.m.: O'Connell rifles a quick pass out to Hunter Renfrow, who races up and gets near the line of scrimmage but is just inches shy of the line. The
Raiders opt to go for it and hand the ball to Jacobs, who finds a hole on the right side and gets the necessary yardage to the Jets 23 for the first.

10:26 p.m.
</item 25>

<item 26>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
The play is being reviewed for a touchdown.

7:41 p.m. – Colorado is called offsides, giving Arizona State a first down at the Buffs' 48.

7:34 p.m. – After scoring a touchdown on its opening possession, Arizona State has three straight three-and-outs.

7:30 p.m. – The Sun Devils record their third sack of the day already, this time forcing fourth down for the Buffaloes. Safe to say their defense came prepared.

End of first quarter: Colorado 7, Arizona State 7

Colorado 7, Arizona State 7

7:17 p.m. TOUCHDOWN – The Buffs tie it up! Needing one yard on the fourth down, Sanders hands it off to Xavier Weaver who weaves his way into the end zone. Its
7-7 in Tempe with two minutes remaining in the first quarter.

On 4th & goal Xavier Weaver takes it in for @CUBuffsFootball 🦬
</item 26>

<item 27>
Chiefs vs. Jets live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-10-01T23:47:00+00:00)
Jets LB CJ Mosley picks off Patrick Mahomes on the first play of the drive. He was looking at TE Travis Kelce on a 35-yard pass but Mosley read it perfectly and
Mahomes underthrew his target. The Jets take over from their own 35 with two timeouts and 18 seconds on the clock.

9:46 p.m.: MISSED FIELD GOAL. Greg Zuerlein's 52-yard attempt hits off the upright to bring a disappointing end to the Jets' drive. Patrick Mahomes and the
Chiefs will have 26 seconds and two timeouts from their own 34 to try and make something happen before the end of the half.

9:43 p.m.: Zach Wilson is marching the troops! The Jets QB is putting together an impressive two-minute drill. He has led an eight-play, 41-yard drive to bring
the Jets to Kansas City's 34 yard line.

Chiefs 20, Jets 12

9:36 p.m.: FIELD GOAL.
</item 27>

<item 28>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
On 4th & goal Xavier Weaver takes it in for @CUBuffsFootball 🦬



This game is tied 💪 pic.twitter.com/bGwGZ7b0IF — FOX College Football (@CFBONFOX) October 7, 2023

7:06 p.m. – Anthony Hankerson gets two first downs for the Buffs on a four-yard run and a 12-yard run.

7:00 p.m. – It was a three-and-out for Colorado, and now it's a three-and-out for Arizona State.

6:54 p.m. – Intentional grounding is called on Shedeur Sanders on first down.

Colorado 0, Arizona State 7

6:47 p.m. TOUCHDOWN – The Sun Devils start quick, scoring a touchdown on its first drive behind Elijhah Badger's 48 yards. Its 7-0 just a few minutes in.

6:35 p.m.
</item 28>

<item 29>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
Its 7-0 just a few minutes in.

6:35 p.m. – The game will begin on the Pac-12 Network Arizona due to the Washington State vs. UCLA game running long.

6:10 p.m. – Starting safety Trevor Wood is out for Colorado. Good news is Shilo Sanders will start.

6:05 p.m. – The Sun Devils are looking to end their eight-gam losing streak against FBS teams. Ironically, their last FBS win was against Colorado when Trenton
Bourguet set a school record for most passing yards in a career start. He's expected to be Arizona State's starting QB tonight.

5:50 p.m. – Colorado to debut new helmets in Tempe.

5:20 p.m. – The Buffs have entered the chat.

MORE: Best Colorado player prop odds for Week 6 college football matchup against Arizona State

How to watch Colorado vs. Arizona State

Date : Saturday, Oct.
</item 29>

<item 30>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
"For the big boys, for Blake, for myself, that's music to our ears that he has the confidence in us to go get the extra yard or two yards. That's who we are."

Michigan played to win the game. Ohio State, not so much. The Buckeyes settled for a 52-yard field goal late in the first half, which Jayden Fielding missed
wide left.

Even when Ohio State tied the score at 17-17 with 6:08 left in the third quarter on an up-tempo drive that featured eight straight run plays and a TreVeyon
Henderson touchdown, Michigan answered. The Wolverines scored on every drive in the second half – three field goals and a touchdown.

"It goes back to how they prepare, how they attack things and how they work," Moore said. "I would be doing them a disservice if I went out there and was
conservative."

Say what you will about the adults who were involved in the in-person scouting scandal.
</item 30>

<item 31>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
Arizona State

Date : Saturday, Oct. 7

: Saturday, Oct. 7 Time : 6:30 p.m. ET

: 6:30 p.m. ET Location : Mountain America Stadium in Tempe, Arizona

: Mountain America Stadium in Tempe, Arizona TV channel : Pac-12 Network

: Pac-12 Network Live stream: Pac-12 Network, Fubo

It'll be a sold out Mountain America Stadium in Tempe. Colorado-Arizona State kicks off at 6:30 p.m. ET on Saturday, Oct. 7. Viewing is available only on Pac-12
Network for those who have the cable extension. Streaming the game is available through Fubo, which offers a free trial.
</item 31>

<item 32>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
It looked like that score might be the difference, particularly after Fields fumbled away the ball again on the next possession, but the Bears' defense put the
ball back in his hands in the final minutes. Fields delivered.

Facing 3rd & 10 outside of field goal range, Fields hit an open D.J. Moore for a 36-yard gain. At that point, all the Bears needed to do was kneel and put Cairo
Santos in position to win the game. Santos drilled the 30-yard attempt with 10 seconds remaining, and that would seal it for Chicago.

MORE: Vikings playoff chances after loss to Bears

As he embarks on a crucial stretch that could determine his future with the Bears, Fields flashed the good and the bad. He was excellent on Chicago's opening
drive, albeit one that ended without points, but missed throws and costly turnovers allowed the Vikings to hang around.
</item 32>

<item 33>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
ANN ARBOR, Mich. – Michigan quarterback J.J. McCarthy heard Zak Zinter scream. McCarthy saw tackle Karsen Barnhart holding Zinter's foot in the air. This was a
gruesome scene at Michigan Stadium on Saturday.

No. 3 Michigan lost their senior All-American guard to a broken tibia and fibula with 2:19 left in the third quarter of a tie game with No. 2 Ohio State. Zinter
was carted off in what could have been a turning point in the other direction given his value on the interior line.

"It was a sight that I wouldn't wish upon anyone to see," McCarthy said. "At that moment, seeing the look in everyone's eyes, seeing them rally together, it was
spiritual, honestly. It was a different drive that hit on everybody."

On the next play, senior running back Blake Corum finally broke through the second level of the Buckeyes' defense for a 22-yard go-ahead touchdown.
</item 33>

<item 34>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
– UCLA misses the field goal! RJ Lopez's 24-yard attempt hits the left upright and is no good. The Bruins keep a one-point lead with a 1:37 left in the second
quarter.

9:03 p.m. PENALTY – Shilo Sanders is ejected for targeting after a hit on Carsen Ryan. He will be out for the remainder of the game.

Shilo Sanders was disqualified for targeting after this hit pic.twitter.com/1EJ7IOdKKs — FOX College Football (@CFBONFOX) October 29, 2023

8:58 p.m. – Colorado goes three-and-out, unable to score on any turnovers. For UCLA, Garbers is back, and he takes a 17-yard run to the UCLA 37 for a first
down.

8:51 p.m. INTERCEPTION – Third times a charm! Collin Schlee, who came in for Garbers, is interception by Hunter.
</item 34>

<item 35>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
UCLA topped Colorado 28-16 at the Rose Bowl in Deion Sanders and Chip Kelly's only Pac-12 matchup.

The Bruins improved to 6-2, clinching bowl eligibility and keeping them alive in the Pac-12 race with a 3-2 league mark.

In his third start of the season, Bruins' QB Ethan Garbers passed for 269 yards and two touchdowns. He and Collin Schlee combined for two interceptions in
UCLA's first-half turnover-fest. It had four, including two fumbles by Carson Steele. Luckily for Kelly, his team fixed the issue and did not have any turnovers
in the second-half.

Colorado, on the other hand, could not figure out how to protect QB Shedeur Sanders, who tossed for 217 yards and one touchdown. He was sacked seven times,
tying a season-high.

It didn't help that the Colorado running game was absent in the second half.
</item 35>

<item 36>
Patriots vs. Broncos live score, updates, highlights from NFL Sunday night football game (Sporting News, 2023-12-24T23:00:03+00:00)
The Christmas Eve showdown between the Patriots and the Broncos was expected to be a solid victory by Denver against a team that had won just three games
heading into the contest. It was anything but that.

In a game that it had it all between critical turnovers and scores that came down to the final minute, Patriots kicker Chad Ryland hit a 56-yard field goal to
send the Patriots to a 26-23 victory.

Coming into this game, New England had played the Chiefs tough but lost at home to fall to 3-11 and improve its chances of landing the No. 1 pick in next year's
draft. Denver aimed to get back to the right side of the win column after getting blown out by the Lions in an all-around abysmal performance.

MORE: Chad Ryland redeems himself with game-winning field goal

In this one, it took the Broncos a while once more to put points on the board, with 16 of them coming in the fourth quarter in a comeback effort that proved
just a hit too late.
</item 36>

<item 37>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
It allowed five sacks on Sanders, bringing the season total to a nation-leading 31. The defense picked up five sacks themselves to maintain pressure on Trenton
Bourguet.

For Arizona State, Bourguet put all he could into Saturday's narrow loss. He's one of two healthy quarterbacks on the roster, and passed for 335 yards and a
touchdown. The Sun Devils had a real shot at their first conference win. But as the game came to a close, Bourguet seemed roughed up and slow, though he did
drive the team down the field 94 yards in 13 plays for the game-tying touchdown with 50 seconds left.

Luckily for Arizona State, next week is a bye week. What's not so lucky is that it'll go on to play three ranked teams over the following three weeks.

We didn't see the worst of either team, though we didn't see the best either. Colorado needed a bounce back win and got one.
</item 37>

<item 38>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
10:42 p.m.: A 15-yard facemask penalty on Broncos WR Marvin Mims Jr. backed up the offense and the Vikings' defense held strong again as a result. Here comes
Will Lutz for his fifth field goal attempt of the game.

10:38 p.m.: INTERCEPTION! Joshua Dobbs was hit as he threw and Broncos CB Ja'Quan McMillan came up with the pick. It was LB Josey Jewell who brought the
pressure on Dobbs. Denver takes over from the Vikings' 9-yard line after McMillan picked up nine yards on the interception return.

Vikings 17, Broncos 12

10:34 p.m.: FIELD GOAL — Will Lutz buries his fourth field goal of the day, this time from 37 yards. Lutz has been automatic in this one, going a perfect
4-for-4 to account for all of Denver's points.

10:32 p.m.
</item 38>

<item 39>
Inter Miami vs FC Cincinnati live score, result, updates, highlights with Lionel Messi's MLS playoffs on line (Sporting News, 2023-10-07T21:30:00+00:00)
Álvaro Barreal off the rebound to give @fccincinnati the lead late against Inter Miami. pic.twitter.com/DpZEQ2O01H — Major League Soccer (@MLS) October 8, 2023

76th min: Two more changes for Inter Miami, as Josef Martinez is curiously withdrawn, replaced by Nick Stefanelli. Robert Taylor also enters for DeAndre Yedlin.
They have to win to stay alive in the MLS playoff race.

67th min: Chance, FC Cincinnati! ANOTHER BONKERS SAVE BY DRAKE CALLENDER! HE'S UNBEATABLE TONIGHT! Aaron Boupendza crosses to Brandon Vazquez on the counter,
and while the latter is clean through on goal, Callender comes across his goal to make a sensational stop!

The flag goes up, meaning it won't count as a save, but the replay looked incredibly close, so Callender's stop means that VAR does not have a chance to
intervene.
</item 39>

<item 40>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
Colorado fans, you're back. For now.

A 43-yard pass from Shedeur Sanders on the Buffaloes' final drive helped set up Alejandro Mata for the game-winning 43-yard field goal with 12 seconds left,
delivering Colorado the 27-24 win over Arizona State for their first Pac-12 win of the season. It snaps their eight-game conference losing streak.

Sanders had a mediocre day by his lofty standards, but his 239 yards and a touchdown were enough in perhaps Colorado's most crucial game so far. It brought the
team to 4-2, but had it lost, it would have been much harder for the Buffs to finish the season bowl eligible. A win gives them a leg up in a competitive
conference, particularly facing four ranked teams down the stretch of the season.

If Colorado wants to solidify a bowl game, it'll have to fix many things, one of them being the offensive line.
</item 40>

<item 41>
Browns survive Bears Hail Mary on wild, near-catch by Darnell Mooney: 'Damn near s— myself' (Sporting News, 2023-12-17T23:06:30+00:00)
"I damn near s— myself, dog," Njoku said, per The Athletic's Zac Jackson.

The Bears' sideline appeared convinced it had won. Fields said that as the ball began to fall into Mooney's hands, the Chicago sideline began to erupt before
realizing the ball would not be ending in Bears' hands.

Fields' counterpart, Joe Flacco, could only watch on the jumbotron as the play unfolded. He had just driven the Browns to the go-ahead score the drive before.
In his 16 years in the NFL, he's seen a lot, and he knew to hold off on any celebration until the game was official.

"When you watch and or are a part of all the games that go on every week, you know not to get excited until that clock hits zero," Flacco said.
</item 41>

<item 42>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
PENALTY – Sun Devils Ed Woods is ejected for targeting. He will miss the remainder of this game as well as the first half against Washington in two weeks.

9:10 p.m. – That's the fourth sack allowed by the Colorado O-line. The Buffaloes now lead FBS with most sacks allowed this season at 30.

8:52 p.m. – Skattebo is heating up under the sun. He's added 24 rushing yards from Arizona State's possession.

End of second quarter: Colorado 14, Arizona Sate 17

Colorado 14, Arizona State 17

8:20 p.m. FIELD GOAL – Dario Longhetto nails a 33-yard field goal to end the half. The Sun Devils have a narrow lead over the Buffs at the halfway mark.

Colorado 14, Arizona State 14

8:14 p.m. TOUCHDOWN – Sanders ties it up! The QB keeps it for 16 yards and a touchdown.
</item 42>

<item 43>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
Colorado takes over on the ASU 25.

SHEDEUR TO ANTONIO FOR A HUGE GAIN 🦬@CUBuffsFootball pic.twitter.com/tvfWjRWWAE — FOX College Football (@CFBONFOX) October 8, 2023

Colorado 24, Arizona State 24

10:11 p.m. TOUCHDOWN – Don't count the Sun Devils out yet! Bourguet finds Troy Omeire on a 15-yard pass to tie it up. Only 50 seconds remain.

9:48 p.m. – It's blocked! Carter Stoutmire gets in front of the 52-yard field goal attempt from Longhetto to deny a Sun Devil score.

9:38 p.m. FIELD GOAL – Alejandro Mata nails a 42-yard field goal to extend Colorado's lead to seven. Ten minutes are left in the game.

9:35 p.m. – That's a huge run for the Buffaloes!
</item 43>

<item 44>
Colorado vs. UCLA live score, updates, highlights from Week 9 college football game (Sporting News, 2023-10-28T22:08:03+00:00)
Collin Schlee wasn't going to be kept out of the end zone 💪@UCLAFootball makes it 28-9 pic.twitter.com/MtTdXmvF6B — FOX College Football (@CFBONFOX) October 29,
2023

10:43 p.m. – Harden going the distance with 25-yards and a hurdle.

Colorado 9, UCLA 21

10:23 p.m. TOUCHDOWN – Too easy for TJ Harden. He caps off an 80-yard drive with a short run for a touchdown. UCLA extends its lead to 12 with 14 minutes on the
clock. Can the Buffaloes finally connect for a touchdown before its too late?
</item 44>

<item 45>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
COURTLAND SUTTON INCREDIBLE 4TH DOWN GRAB ‼️



🎥: @NFL

pic.twitter.com/T0Mrch9Tf9 — The Sporting News (@sportingnews) November 20, 2023

Vikings 20, Broncos 15

11:02 p.m.: FIELD GOAL — Greg Joseph knocks it in from 30 yards. The Vikings' offense was moving, and it did its job by chewing a lot of clock on a 14-play,
seven-minute and 20-second drive. Minnesota stalled out on Denver's 12-yard line, settling for a field goal.

Can the Vikings' defense keep the Broncos out of the end zone as it has all night? The drive of the game is coming up.

10:57 p.m.: The spot on the field was overturned! Ty Chandler was ruled just short of the line to gain, setting up a 4th & inches.
</item 45>

<item 46>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
The Vikings decided to go for it and Joshua Dobbs picked up the first down on a QB sneak.

10:54 p.m.: Ty Chandler continues to rumble. The spell RB picked up a massive gain on 3rd & 20 and it appeared that he got the first down, but the spot on the
field is under review. This could be a crucial call.

10:48 p.m.: It looked like it was going to be a three-and-out for the Vikings offense but a fake punt has kept the drive alive! Ty Chandler picked up 31 yards
on a gutsy call from head coach Kevin O'Connell to bring the ball into Denver's territory.

Vikings 17, Broncos 15

10:43 p.m.: FIELD GOAL — Will Lutz knocks one in from 28 yards, his fifth made field goal of the day. Lutz has been the Broncos' lone source of offense,
bringing Denver within one score with 10:37 to play in the game.
</item 46>

<item 47>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
LAST WEEK: Despite splitting first-half snaps almost evenly and losing out on second-half snaps considerably, McLaughlin made three splash plays of 21, 22 and
38 yards including a touchdown on a tipped-then-secured designed screen that pierced through the middle of the Jets defense. Those three touches were his best
-- his other nine touches each failed to exceed 3 yards. And as mentioned two sentences ago, he played just 10 snaps in the second half when the Broncos were
trailing.

FILM: McLaughlin has good vision and speed, both of which were essential in reading the Jets defense at the first and second levels and choosing the correct
paths to run on his big plays. His lateral agility was a differentiator on his touchdown catch. McLaughlin's worst asset is his power as he just won't finish
runs with physicality like his backfield mates do.
</item 47>

<item 48>
Browns survive Bears Hail Mary on wild, near-catch by Darnell Mooney: 'Damn near s— myself' (Sporting News, 2023-12-17T23:06:30+00:00)
"And what a nice play by T Scott to put us in position and, again, we were just too far back. We ended up throwing the Hail Mary at the end and we had a chance
there too, that's just about focus and concentration at the very end and making a really good play."

Chicago had plenty of other issues that contributed to coming up short to the Browns. The Bears' only touchdowns came when an interception spotted Chicago at
the Browns' 1-yard line and another on a pick-six. The offense went three-and-out eight times. And rather than try for a go-ahead, 54-yard field goal, the Bears
opted for a Hail Mary from the Browns' 37 with no time left in the first half, leading to Fields' first interception. The only two Chicago turnovers came on
Fields' Hail Mary tries.
</item 48>

<item 49>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Three of the seven teams passed, resulting in one first down, one sack and Hurts’ interception. Of these three teams, only the Eagles lost the game.

3. The 49ers lost Sunday when their rookie kicker missed from 41 yards. Is San Francisco wise trusting a championship roster to a rookie’s foot come playoff
time?

The 49ers raised eyebrows among some when they used their second-highest pick in the 2023 draft — a third-round choice, 99th overall — for a kicker. The
selection of Michigan’s Jake Moody gave the 49ers a cost-effective successor to veteran Robbie Gould. General manager John Lynch called Moody a potentially
“foundational” player whose stock in the draft was so high, other teams were trying to trade ahead of San Francisco for a shot at him.

Who do you want lining up the potential winning kick in a Super Bowl?
</item 49>

<item 50>
Colorado vs. Arizona State live score, updates, highlights from Week 6 college football game (Sporting News, 2023-10-07T21:21:03+00:00)
9:35 p.m. – That's a huge run for the Buffaloes! Weaver returns it 51 yards, only stopping after tripping himself up. Colorado is 25 yards away from another
touchdown.

Colorado 21, Arizona State 17

9:26 p.m. TOUCHDOWN – Colorado pulls ahead! Sanders finds Javon Antonio for a 9-yard touchdown, his first of the year. It's now a four-point lead for Colorado
with 14 minutes to go.

Buffs are up thanks to @7asavage



CU 21, ASU 17



📺 Pac-12 Network pic.twitter.com/3R8w2Qdm9e — Colorado Buffaloes Football (@CUBuffsFootball) October 8, 2023

End of third quarter: Colorado 14, Arizona State 17

9:13 p.m. PENALTY – Sun Devils Ed Woods is ejected for targeting.
</item 50>
=== END ITEM id=a0a8a241d42359b7 ===
