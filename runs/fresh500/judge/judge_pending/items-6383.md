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

This file has 2 items.

=== ITEM id=559ff62307d3a96d ===
Gold sentences and facts:
Sentence 0: The new man on the Vikings, Josh Dobbs, keeps producing the same results they were enjoying offensively with Kirk Cousins, thanks to more help from the running game for Kevin O'Connell and the defense overall under Brian Flores.
  Fact 0.0: Josh Dobbs is the new man on the Vikings.
  Fact 0.1: Josh Dobbs keeps producing the same offensive results the Vikings enjoyed with Kirk Cousins.
  Fact 0.2: The Vikings' offensive results are thanks to more help from the running game for Kevin O'Connell.
  Fact 0.3: The Vikings' defense overall is thanks to Brian Flores.
Sentence 1: The Bears' defense is all over the Vikings tonight, and Minnesota can't get out of its own way.
  Fact 1.0: The Bears' defense is all over the Vikings tonight.
  Fact 1.1: Minnesota can't get out of its own way tonight.

Retrieved items:
<item 1>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
It looked like that score might be the difference, particularly after Fields fumbled away the ball again on the next possession, but the Bears' defense put the
ball back in his hands in the final minutes. Fields delivered.

Facing 3rd & 10 outside of field goal range, Fields hit an open D.J. Moore for a 36-yard gain. At that point, all the Bears needed to do was kneel and put Cairo
Santos in position to win the game. Santos drilled the 30-yard attempt with 10 seconds remaining, and that would seal it for Chicago.

MORE: Vikings playoff chances after loss to Bears

As he embarks on a crucial stretch that could determine his future with the Bears, Fields flashed the good and the bad. He was excellent on Chicago's opening
drive, albeit one that ended without points, but missed throws and costly turnovers allowed the Vikings to hang around.
</item 1>

<item 2>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
The Vikings decided to go for it and Joshua Dobbs picked up the first down on a QB sneak.

10:54 p.m.: Ty Chandler continues to rumble. The spell RB picked up a massive gain on 3rd & 20 and it appeared that he got the first down, but the spot on the
field is under review. This could be a crucial call.

10:48 p.m.: It looked like it was going to be a three-and-out for the Vikings offense but a fake punt has kept the drive alive! Ty Chandler picked up 31 yards
on a gutsy call from head coach Kevin O'Connell to bring the ball into Denver's territory.

Vikings 17, Broncos 15

10:43 p.m.: FIELD GOAL — Will Lutz knocks one in from 28 yards, his fifth made field goal of the day. Lutz has been the Broncos' lone source of offense,
bringing Denver within one score with 10:37 to play in the game.
</item 2>

<item 3>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
Broncos 3, Vikings 0

8:30 p.m.: FIELD GOAL — Will Lutz buries a 31-yarder to get the Broncos on the board. The Vikings' defense held strong after the turnover. LB Danielle Hunter
came up with a timely sack to force a 3rd & 15 and the Broncos couldn't convert.

8:26 p.m.: FUMBLE! Vikings QB Joshua Dobbs attempted to pick up a first down on 3rd & 1 and he was absolutely popped by SS Kareem Jackson. LB Baron Browning
pried the ball loose as Dobbs was hit and the Broncos recovered the fumble, taking over at Minnesota's 30.

8:24 p.m.: The Vikings received to start the game and after a touchback on the opening kick, we are underway!

Pregame

8:21 p.m.: Broncos legend Peyton Manning shows some love to Vikings star WR Justin Jefferson ahead of the game.
</item 3>

<item 4>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
The honeymoon period is over for Joshua Dobbs in Minnesota.

The folk hero quarterback threw four interceptions in the Vikings' 12-10 "Monday Night Football" loss to the Bears, leading a sluggish offense that didn't find
its footing until the fourth quarter in a game that Minnesota wouldn't have needed many points to win.

The Bears' defense swarmed Dobbs throughout the night, sacking him only twice but bringing a great deal of pressure as the defensive backs made plays. Despite
the barrage of turnovers, Chicago largely failed to take advantage. The Bears scored only three points off of the four Dobbs interceptions.

MORE: How Joshua Dobbs got his 'Passtronaut' nickname

Meanwhile, Chicago's first turnover of the night — a deflating fumble by Fields when the Bears had a chance to extend their lead to two possessions — was
quickly turned into a touchdown by the Vikings.
</item 4>

<item 5>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
What do the Giants’ and Vikings’ ownerships think?

“The best first year can be that 7-10 season where you show some promise,” a veteran coach with experience on a half-dozen teams said. “The Giants won a bunch
of games early, people were heaping praise on the head coach, people get the expectation of what the quarterback can be. But oftentimes, you know different
internally because you know the house you are living in. You are inside the walls every single day and you know where the roof leaks, where the foundation is
cracked.”

Buffalo managed such a situation well. The Bills surprisingly reached the playoffs in their first season under Sean McDermott, a euphoric moment after a 17-year
playoff drought. They went 6-10 the next year, then began a steady rise behind Josh Allen and a top defense. There isn’t a Josh Allen on the Giants or Vikings.
</item 5>

<item 6>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Detroit Lions: Have they fixed their defense?

What I think: The Lions are 11.3 EPA per game better on defense from last season to this season, the second-largest gain for any team since last season. The
schedule has something to do with that, but the 2022 defense was so bad, it couldn’t stop Carolina. Detroit will win the NFC North and return to the playoffs,
which will make this season successful no matter what happens from there. But we won’t find out until the postseason just how much better the defense might be,
because the remaining schedule features so many weak offenses. That includes Chicago twice, Green Bay, Denver and Las Vegas.

Exec comment: “Yes, I do buy them. This is a league full of teams who do not really know who they are week to week. Detroit knows who they are, and they play to
their identity. Anytime you know who you are and play to that style, you have a chance to be dangerous.”
</item 6>

<item 7>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
The Broncos will come away with a comeback victory.

11:24 p.m.: The Broncos' pass rush has been all over Joshua Dobbs on this drive and this time, it results in an intentional grounding penalty. The Vikings will
have to burn their final timeout. It's 4th & 25 from their own 21 with 23 seconds remaining.

11:20 p.m.: Joshua Dobbs picks up the first down on a QB sneak on 4th & inches to keep the drive alive with 41 seconds remaining. Timeout Vikings. They have the
ball on their own 36-yard line with one timeout and only need to get into field goal range.

Broncos 21, Vikings 20

11:14 p.m.: TOUCHDOWN! Courtland Sutton hauls in a monster grab over Vikings CB Mekhi Blackmon on the 15-yard TD reception. After an unsuccessful two-point try,
Denver leads 21-20 with 1:03 to play.

11:13 p.m.
</item 7>

<item 8>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
10:01 p.m.: The Vikings are moving the chains. They've picked up two first downs in five plays, gaining 43 yards in the process. Alexander Mattison picked up 23
yards on the ground, and Joshua Dobbs and Jordan Addison connected on an 18-yard pass to pick up the bulk of the yardage.

9:56 p.m.: A holding penalty derailed the Broncos' drive as they came up way short on a 3rd & 20 attempt. Minnesota will take over from its own 31 after a
19-yard punt return from Brandon Powell.

9:54 p.m.: Denver receives to start the second half and we're back in action.

End of first half: Vikings 10, Broncos 9

9:38 p.m.: FIELD GOAL — Will Lutz from 52 yards... it's good! The Broncos kicker steps up to bury a long field goal as the first half comes to a close.
</item 8>

<item 9>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
Check out all of the key moments you might have missed.

Bears vs. Vikings final score

1 2 3 4 F Bears 0 3 3 6 12 Vikings 0 3 0 7 10

Bears vs. Vikings results, highlights from 'Monday Night Football'

(All times Eastern)

Final: Bears 12, Vikings 10

11:07 p.m. — This game is OVER. The Bears don't score a touchdown and barely take advantage of the Vikings' four turnovers, but they walk out of Minnesota a
winner as the Vikings fall back to .500.

Bears 12, Vikings 10

11:04 p.m. FIELD GOAL — The Bears are back in front! Santos drills it, and the Vikings have 10 seconds to work a miracle.

11:03 p.m.
</item 9>

<item 10>
Bears vs. Panthers live score, updates, highlights from NFL 'Thursday Night Football' game (Sporting News, 2023-11-09T23:04:33+00:00)
The Bears and Panthers entered Thursday night looking for progress, not playoff contention. If any team achieved that goal, it was Chicago.

It wasn't an aesthetically pleasing game, but that was never the expectation. The Bears grinded out a 16-13 victory behind a terrific defensive performance, a
solid running game, and a few timely throws by Tyson Bagent.

The Panthers jumped out to an early lead on a punt returned for a touchdown by Ihmir Smith-Marsette, but they never found the end zone again. The only offensive
touchdown of the night came in the third quarter, when D'Onta Foreman rumbled his way into the end zone to give Chicago a 16-10 lead.

NFL WEEK 10 PICKS: Straight up | Against the spread

As it turned out, 16 points was all the Bears needed.
</item 10>

<item 11>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
A perfect catch from Brandon Powell on a perfect pass



📺: #CHIvsMIN on ESPN/ABC

📱: Stream on #NFLPlus https://t.co/J5tLNJHyh1 pic.twitter.com/f6FTBDH6rC — NFL (@NFL) November 28, 2023

9:22 p.m. — Fields had all day to find open receivers on third down and couldn't locate any. Chicago is 0-for-6 on its last six third down opportunities. The
Bears are preparing to punt after the two-minute warning.

9:19 p.m. — Fields hits Moore for a 22-yard gain, but his next pass is nearly intercepted by D.J. Wonnum. Neither offense has been able to string together
positive plays since that opening drive by Chicago.

9:16 p.m. — Dobbs is nearly intercepted by Jaylon Johnson (again) on third down.
</item 11>

<item 12>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
11:03 p.m. — The Vikings are using their two timeouts, but there isn't much they'll be able to do once this hits fourth down. Once the Bears kneel it on third
down, Santos will be running out for what should be an automatic field goal.

11:01 p.m. — Fields hits Moore for 36 yards! That puts the Bears well into field goal range, and it's exactly what Chicago got Moore to do.

11:00 p.m. — A pair of incompletions set up a crucial 3rd & 10 for the Bears. They're not in field goal range at the Vikings' 49.

10:58 p.m. — Fields picks up a first down with his legs to take the Bears just over midfield. Chicago doesn't have timeouts, but there are still 85 seconds on
the clock.

10:55 p.m.
</item 12>

<item 13>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
Viewers in Canada can stream every NFL game via DAZN.

MORE: How Joshua Dobbs got his 'Passtronaut' moniker

Bears vs. Vikings start time

Date: Monday, November 27

Monday, November 27 Start time: 8:15 p.m. ET

Monday's game between the Bears and Vikings will kick off at 8:15 p.m. ET (7:15 p.m. local time) from U.S. Bank Stadium in Minneapolis, Minn.

The Bears haven't beaten the Vikings since 2020, with Minnesota 6-1 against Chicago over the last four seasons. The Vikings are 8-3 at home against the Vikings
since 2012.
</item 13>

<item 14>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
9:30 p.m. — The Bears' defense has suddenly morphed back into an elite unit on these last two plays, forcing intentional grounding by Dobbs and pressuring him
heavily on the following play. It's 3rd & 24 for the Vikings, who might just settle for a gain of a few yards to set up the field goal.

9:27 p.m. — Another first down by K.J. Osborn drives the Vikings into Bears territory, and the Vikings suddenly find themselves 13 yards from the end zone after
Kyler Gordon is called for interfering with T.J. Hockenson. The Vikings have a chance to take the lead with 38 seconds on the clock.

9:25 p.m. — What an effort by Brandon Powell to turn around and make a 28-yard grab while falling to the ground. That's the biggest offensive play of the night
for the Vikings.

A perfect catch from Brandon Powell on a perfect pass
</item 14>

<item 15>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
He's already missed from 48 tonight.

End of third quarter: Bears 6, Vikings 3

10:14 p.m. — The Bears are starting to look respectable on third down again, this time completing to D.J. Moore to move deeper into Vikings territory. Chicago
still might need another first down to give Cairo Santos a fair shot at a field goal.

10:08 p.m. INTERCEPTION — Dobbs throws his third interception of the night! Jaylon Johnson deflected it, Edwards caught it, and interestingly, the Bears have
less favorable field position than they would've if it had fallen incomplete.

And Edwards follows it up with the Bears 3rd INT of the game ‼️
</item 15>

<item 16>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
COURTLAND SUTTON INCREDIBLE 4TH DOWN GRAB ‼️



🎥: @NFL

pic.twitter.com/T0Mrch9Tf9 — The Sporting News (@sportingnews) November 20, 2023

Vikings 20, Broncos 15

11:02 p.m.: FIELD GOAL — Greg Joseph knocks it in from 30 yards. The Vikings' offense was moving, and it did its job by chewing a lot of clock on a 14-play,
seven-minute and 20-second drive. Minnesota stalled out on Denver's 12-yard line, settling for a field goal.

Can the Vikings' defense keep the Broncos out of the end zone as it has all night? The drive of the game is coming up.

10:57 p.m.: The spot on the field was overturned! Ty Chandler was ruled just short of the line to gain, setting up a 4th & inches.
</item 16>

<item 17>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
When it mattered most, though, Fields was poised and sealed the Bears' first win over an NFC North opponent since 2021.

While Chicago's hopes are still extraordinarily distant at 4-8, the Vikings saw their playoff chances take a hit on Monday night. Minnesota (6-6) dropped to the
No. 7 seed in the NFC with the loss, with the Packers, Rams and Saints all just a half-game behind in the wild-card race. While a win would have put the Vikings
in position to compete for the division crown down the stretch, just holding onto a playoff spot will now be a battle for Kevin O'Connell's squad.

MORE: Latest updates on Justin Jefferson's return date

The Sporting News tracked live updates from the "Monday Night Football" game between the Bears and Vikings. Check out all of the key moments you might have
missed.

Bears vs.
</item 17>

<item 18>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
No one has scored a touchdown yet tonight.

10:40 p.m. — Addison's catch stands, and an Alexander Mattison run has the Vikings at the edge of field goal range. They want more than three points, but it's
early enough that they absolutely could settle for a field goal if it got to that point.

10:37 p.m. — Matt Eberflus throws the challenge flag on a nice grab by Addison to give the Vikings a first down. This one looks like it will be tough to
overturn...

10:34 p.m. — Wow, Jordan Addison would've had a walk-in touchdown, but Dobbs' throw takes him out of bounds. Addison couldn't have been more wide open.

10:33 p.m. — Brandon Powell has been the Vikings' biggest playmaker at two key points tonight. He goes 18 yards here to put Minnesota near midfield.

10:29 p.m.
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
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
8:00 p.m. — Will the Josh Dobbs show continue tonight? He’s had good command of the Vikings’ offense in three games since a trade out of Arizona, flashing an
especially strong connection with T.J. Hockenson.

7:45 p.m. — It’s 15 degrees in Minnesota with a feels like of 2, so the roof will come in handy tonight at U.S. Bank Stadium.

7:25 p.m. — Vikings legend Adrian Peterson is in the building to watch his former team.

7:17 p.m. — The Bears enter tonight with the No. 1 and No. 4 picks in the 2024 NFL Draft, and they'll remain in those slots with or without a loss thanks to the
strength of schedule tiebreaker.

7:10 p.m. — Heading into Week 13, tonight's game is the difference between the No. 6 and No. 7 seed for the Vikings.
</item 20>

<item 21>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
10:42 p.m.: A 15-yard facemask penalty on Broncos WR Marvin Mims Jr. backed up the offense and the Vikings' defense held strong again as a result. Here comes
Will Lutz for his fifth field goal attempt of the game.

10:38 p.m.: INTERCEPTION! Joshua Dobbs was hit as he threw and Broncos CB Ja'Quan McMillan came up with the pick. It was LB Josey Jewell who brought the
pressure on Dobbs. Denver takes over from the Vikings' 9-yard line after McMillan picked up nine yards on the interception return.

Vikings 17, Broncos 12

10:34 p.m.: FIELD GOAL — Will Lutz buries his fourth field goal of the day, this time from 37 yards. Lutz has been automatic in this one, going a perfect
4-for-4 to account for all of Denver's points.

10:32 p.m.
</item 21>

<item 22>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
Denver punted to Minnesota's 25, where Joshua Dobbs and the offense will take over.

Vikings 7, Broncos 3

8:56 p.m.: TOUCHDOWN! Joshua Dobbs, are you kidding me?! Dobbs scrambled out right and looked like he had nowhere to go. The QB shed a tackle on the sidelines
and regained his composure, finding TE Josh Oliver wide open in the end zone for a touchdown after the play broke down.

End of first quarter: Broncos 3, Vikings 0

8:53 p.m.: The Vikings' run game is marching the offense down the field. Spell RB Ty Chandler has collected 29 total yards on this drive while starting RB
Alexander Mattison has picked up 27 yards. Minnesota is down to Denver's 4-yard line as the first quarter comes to a close.

8:44 p.m.: The Vikings' defense responds with a stop of their own.
</item 22>

<item 23>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
The Bears defense comes up big with a 4th down stop



📺: #CHIvsMIN on ESPN/ABC

📱: Stream on #NFLPlus https://t.co/J5tLNJHyh1 pic.twitter.com/yndUqwgIbf — NFL (@NFL) November 28, 2023

9:47 p.m. — The Bears answer right back and sack Dobbs, with Sweat and Brisker in there to take him down.

9:46 p.m. — Alexander Mattison has drawn the ire of Vikings fans all season, but he just got Minnesota's second half of to a booming start with a 21-yard run.

End of first half: Bears 3, Vikings 3

9:32 p.m. FIELD GOAL — Greg Joseph drills it from 34 yards out, and this mess of a game is all tied at three entering the half.

9:30 p.m.
</item 23>

<item 24>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
10:55 p.m. — Fields hits Moore for a 16-yard gain on the first play of the drive, gathering some momentum for the Bears ahead of the two-minute warning. Chicago
has plenty of time to sneak into field goal range.

10:52 p.m. — Now it's the Vikings' turn to throw behind the line of scrimmage, which means it's the Vikings' turn to lose yardage. Minnesota passes on a long
field goal attempt and instead will punt it away with 2:36 remaining and the lead just a point.

10:49 p.m. FUMBLE — Fields loses the ball AGAIN. Josh Metellus knocks it out for the second time, and this time Anthony Barr recovers. This has been an ugly,
ugly sequence for the Bears.

10:47 p.m. — Fields throws behind the line of scrimmage to Mooney, and Mooney is predictably dropped for a four-yard loss. That play call has not worked for the
Bears in this half.
</item 24>

<item 25>
NFL Fantasy Football Week 6 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-12T21:23:16+00:00)
Weekly Breakdown MATCHUP @ CHI MIN -2.5 O/U 44.5 OPP VS WR 20th PROJ PTS 10.7 WR RNK 33rd YTD Stats REC 13 TAR 26 REYDS 166 TD 2 FPTS/G 8.3 No doubt there's
some potential here, but some hunches keep me from falling for Osborn this week. One: I think the Vikings will try to get their run game going since they don't
have Justin Jefferson. Two: Jordan Addison is far more explosive and T.J. Hockenson has been a much more relied-upon weapon. They should have more targets than
Osborn. And the expected zone coverage Chicago will play further will limit Osborn unless he sees more targets than expected.
</item 25>

<item 26>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
It's 4th & 10, and Chicago is lining up to got for it.

8:36 p.m. — Sacks are killing the Bears in this game. Multiple Vikings defenders wrap up Fields for a 12-yard loss and quickly set Chicago back to 2nd & 22.

8:35 p.m. — The Bears' offense is picking up where it left off. After Fields takes off for 14 yards, he hits Roschon Johnson for 22 yards to take Chicago into
Vikings territory.

8:31 p.m. — That's what the Bears got Montez Sweat to do. Sweat sacks Dobbs on third down to force a quick three-and-out and get the ball right back in Fields'
hands.

8:27 p.m. — A great start for the Bears ends with zero points as Cairo Santos misses a 48-yard field goal. That's a deflating sequence for Chicago.

8:25 p.m. — The rookie Ivan Pace Jr.
</item 26>

<item 27>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
Denver forced a turnover on downs on Minnesota's final drive, extending its win streak to four games while handing the Vikings their first loss in five weeks.

If you missed any of the "Sunday Night Football" action, The Sporting News had you covered with live updates, highlights and more throughout the game.

Vikings vs. Broncos final score

1 2 3 4 F Vikings 0 10 7 3 20 Broncos 3 6 0 12 21

Vikings vs. Broncos results, highlights from 'Sunday Night Football'

(All times Eastern)

Final: Broncos 21, Vikings 20

11:25 p.m.: TURNOVER ON DOWNS — Joshua Dobbs stepped into a big throw across the middle but no one was home. That'll do it. The Broncos will come away with a
comeback victory.

11:24 p.m.
</item 27>

<item 28>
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
</item 28>

<item 29>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
8:44 p.m.: The Vikings' defense responds with a stop of their own. A quick three-and-out for Russell Wilson and the Broncos. Minnesota will take over from its
own 35 after a 12-yard punt return from Brandon Powell. Broncos lead 3-0 with 5:01 to play in the first quarter.

8:38 p.m.: Joshua Dobbs had the Vikings' offense moving but the Broncos' defense came up with a big stop on 3rd & 8. Minnesota had picked up 28 yards in six
plays but Dobbs was nearly picked off on third down, forcing a punt. Denver will take over from its own 25-yard line after a touchback.

8:32 p.m.: Joshua Dobbs was evaluated in the medical tent after taking a big hit on the last drive, but he did not miss a snap at QB for the Vikings.

Broncos 3, Vikings 0

8:30 p.m.
</item 29>

<item 30>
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
</item 30>

<item 31>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
6 and No. 7 seed for the Vikings. The ramifications could be much bigger than that, though. A loss would mean the Packers, Rams and Saints only trail Minnesota
by a half-game in the wild card race, while a win would keep the Vikings well within striking distance in the NFC North.

6:55 p.m. — D'Onta Foreman remains out for the Bears, along with CB Tyrique Stevenson.

6:40 p.m. — There's no understating the importance of these final six games for Justin Fields, who is fighting to prove he's the Bears' franchise quarterback.
Chicago has a strong chance of landing the No. 1 overall pick in April's draft, thanks to the Panthers' ugly season.

6:20 p.m. — The Vikings are officially without Justin Jefferson tonight, as they'll hold out their star receiver until they return from their bye in Week 14.

Vikings officially downgraded WR Justin Jefferson to out for tonight’s game vs. the Bears.
</item 31>

<item 32>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
8:25 p.m. — The rookie Ivan Pace Jr. finally gets to Fields and drops him for a five-yard loss. It'll be 3rd & long for the Bears.

8:24 p.m. — Fields throws on the run to find Roschon Johnson for a first down, and he quickly follows up with a 13-yard pass to Khalil Herbert. The Bears are
driving, and Fields doesn't have an incompletion yet.

8:21 p.m. — The Bears have taken it into Vikings territory with a string of short gains. For Chicago, that's progress.

8:19 p.m. — Fields finds Moore for a short gain and the first 1st down of the night.

8:16 p.m. — The Bears will start with the ball on the road, looking to build early momentum.

8:00 p.m. — Will the Josh Dobbs show continue tonight?
</item 32>

<item 33>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
Denver takes over from its own 34 on a much-needed turnover.

10:13 p.m.: The Broncos offense is really struggling to move the ball on some of these drives tonight. It's another three-and-out after Russell Wilson couldn't
link up with Marvin Mims Jr. on 3rd & 3. The Vikings will take over from their own 25 with 6:23 remaining in the quarter after a touchback on the punt.

Vikings 17, Broncos 9

10:06 p.m.: TOUCHDOWN! Joshua Dobbs scrambles for 10 yards into the end zone to give the Vikings a 17-9 lead.

10:04 p.m.: Broncos CB Patrick Surtain II was flagged for a blatant defensive pass interference call on an interception on 3rd & 13. Automatic first down for
Minnesota, bringing it into the red zone.

10:01 p.m.: The Vikings are moving the chains.
</item 33>

<item 34>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
That play call has not worked for the Bears in this half.

Vikings 10, Bears 9

10:43 p.m. TOUCHDOWN — The Vikings turn the Fields fumble into the first touchdown of the night! Hockenson goes up and gets Dobbs' pass for the score. The
Vikings lead, 10-9.

The first TD of the game is a Dobbs dot to Hockenson!



📺: #CHIvsMIN on ESPN/ABC

📱: Stream on #NFLPlus https://t.co/J5tLNJHyh1 pic.twitter.com/b1IiFoqcqo — NFL (@NFL) November 28, 2023

10:41 p.m. — Dobbs hits Hockenson and pushes the Vikings into the red zone. Minnesota is driving. No one has scored a touchdown yet tonight.

10:40 p.m.
</item 34>

<item 35>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
The Broncos completed a major comeback in the Mile High City.

Both Denver and Minnesota entered "Sunday Night Football" on red-hot win streaks but only one team could keep the momentum rolling. It looked like it was going
to be Joshua Dobbs and the Vikings for the majority of the contest, but the Broncos wouldn't let up.

Trailing by eight points going into the final frame, Denver's offense finally woke up in the game's biggest moment. The Broncos hadn't found the end zone all
night but Russell Wilson still found a way to lead an impressive game-winning drive in the final three minutes.

Courtland Sutton was as clutch as can be, coming up with a key catch on fourth down to keep the drive alive. When Denver brought the ball into the red zone
where it had stalled out several times throughout the night, Wilson went right back to his guy Sutton.

Sutton hauled in a monster touchdown reception to give the Broncos a one-point lead with a minute remaining, and Dobbs had run out of magic.
</item 35>

<item 36>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
He's responsible for all of Denver's points as it trails 10-9.

9:35 p.m.: Russell Wilson has the Broncos' offense moving. He's delivered four complete passes for 46 yards, bringing Denver down to Minnesota's 34-yard line
with 11 seconds on the clock. The Broncos have one timeout remaining.

9:27 p.m.: Alexander Mattison was stuffed on a three-yard run, then Joshua Dobbs couldn't find his RB on a swing route on 3rd down, forcing a punt. The Broncos
will start their drive from their own 25 with 1:11 remaining in the half after a touchback on the punt.

9:24 p.m.: Joshua Dobbs connected on a 17-yard pass to Jordan Addison and a 10-yard pass to TJ Hockenson to bring Minnesota to its own 48 at the two-minute
warning. It will be 2nd & 5 coming out of the break.

9:21 p.m.
</item 36>

<item 37>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
3 wide receiver in the offense behind Justin Jefferson and K.J. Osborn, but even with the donut Addison still has a five-catch lead on Osborn on the season with
68 more yards gained.

THIS WEEK: You can bank on the Vikings reversing course against the Chiefs. Two of the past three offenses against Kansas City wound up throwing at least 71% of
their snaps. The team that didn't? Chicago, who was so badly blown out by halftime that they ran the ball 55% of their second-half snaps just to get out of
Arrowhead.

CHIEFS: Have been stout against receivers all season long, ranking top-five in catch rate allowed (53.4%) and YAC/reception allowed (2.96), and sixth-best in
yards per catch given up (11.1).
</item 37>

<item 38>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
That just hung up there. The Bears have been all over Dobbs and the Vikings' offense early on. A taunting penalty after the play hurts Chicago's field position.

Bears 3, Vikings 0

8:44 p.m. FIELD GOAL — The drive fizzles out, and the Bears opt to kick the field goal on 4th & 3. It's good. The Bears are out to an early 3-0 lead, but
they've left plenty of points on the board.

End of first quarter: Bears 0, Vikings 0

8:39 p.m. — What a play by Fields to get the ball to a wide open Kmet! The Vikings brought intense pressure, allowing Kmet to get wide open and go for 24 yards.
The Bears are in business.

8:38 p.m. — 2nd & 22 becomes 2nd & 27, but the Bears make up 17 yards on two plays.
</item 38>

<item 39>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
9:04 p.m. — Dobbs is picked off again! That's two interceptions and just nine passing yards for the Vikings quarterback, but this one doesn't look like his
fault - Jordan Addison saw it bounce off his hands. It's Jaquan Brisker with the pick.

9:01 p.m. — Another penalty gifts the Vikings a first down... Both teams are piling on the mistakes.

8:58 p.m. — A roughing-the-passer call goes against the Bears and gives the Vikings some breathing room early in the drive.

8:54 p.m. — Fields overthrows Darnell Mooney on third down, and Mooney gets destroyed in a collision. The Vikings will get the ball back, still somehow only
trailing by three. Fields will want that one back.

8:50 p.m. INTERCEPTION — Jaylon Johnson intercepts a throw from Dobbs! That just hung up there.
</item 39>

<item 40>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
Justin Jones nearly had it, but it was Kyler Gordon who came away with it. Everything the Vikings have done on the offensive side of the ball tonight looks like
a chore.

10:24 p.m. — A third down catch by Jordan Addison extends the drive for Minnesota. Addison only has 25 yards tonight.

10:23 p.m. — Ty Chandler gets the ball on second down and gets nothing. Chandler has not looked very effective tonight with 11 yards on five touches.

Bears 9, Vikings 3

10:18 p.m. FIELD GOAL — After Santos missed from 48 earlier, he drills it from 55. It's 9-3, Cubs Bears.

10:16 p.m. — Byron Murphy comes in to break up a third down pass by Fields, and Santos will come out for a long 55-yard field. He's already missed from 48
tonight.
</item 40>

<item 41>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
These game plans were conservative enough to signal a potential in-season quarterback change. Denver faces Green Bay and Kansas City over the next two weeks
before heading into its Week 9 bye.

5. You play to win the game, but can you win too quickly? The Giants and Vikings are test cases.

The New York Giants and Minnesota Vikings exceeded expectations under first-year head coaches in 2022. Both reached the playoffs. Both are struggling in their
second seasons, facing difficult questions about the future. Would they have been better off enjoying only moderate success early? That could depend on how well
the football leadership has communicated with ownership.

Every head coach and general manager wants to win as much as possible, but the goal is to build for the long term, which can require time to do things with
sustainability in mind. Bad teams that win right away can reset expectations for fans and ownership, making it less practical to take one step backward in the
short term for a better shot at taking two steps forward down the line.
</item 41>

<item 42>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
And Edwards follows it up with the Bears 3rd INT of the game ‼️



📺: #CHIvsMIN on ESPN/ABC

📱: Stream on #NFLPlus https://t.co/J5tLNJHyh1 pic.twitter.com/2d4C1s2O09 — NFL (@NFL) November 28, 2023

10:06 p.m. — After a hold by Jaylon Johnson gifts the Vikings a first down, they still can't capitalize. Ty Chandler can't make T.J. Edwards miss on third down,
so Minnesota will go for it on fourth down.

10:02 p.m. — The running game is working, the passing game is not for the Vikings. Mattison has 19 yards three plays into this drive for Minnesota.

Bears 6, Vikings 3

9:58 p.m.
</item 42>

<item 43>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
He goes 18 yards here to put Minnesota near midfield.

10:29 p.m. FUMBLE — That's exactly what CAN'T happen if you're the Bears. Fields loses the football, Sheldon Day recovers, and the Bears waste an opportunity to
make this a two-score game.

Josh Metellus forces a fumble and the Vikings take over 😤



📺: #CHIvsMIN on ESPN/ABC

📱: Stream on #NFLPlus https://t.co/J5tLNJHyh1 pic.twitter.com/fKnE0eTxsP — NFL (@NFL) November 28, 2023

10:27 p.m. — Fields finds Mooney for a big third down conversion as the Bears get firmly into field goal range.

10:25 p.m. INTERCEPTION — Josh Dobbs throws his FOURTH interception of the night. Justin Jones nearly had it, but it was Kyler Gordon who came away with it.
</item 43>

<item 44>
NFL Fantasy Football Week 5 Lineup Decisions: Starts, Sits, Sleepers, Busts to know for every game (CBSSports.com, 2023-10-04T21:56:25+00:00)
LAST WEEK: Total disaster. In a gamescript that actually gave Minnesota a chance to -- gasp! -- run the ball, Kirk Cousins barely threw the ball and Addison
went catchless on one target. There was also a major reduction in snaps played, down to 58%. His season-low was 56% from Week 1.

MATCHUP: With the Vikings capable of running the ball, the offense went with heavier formations. Backup tight end Josh Oliver played about as many snaps as he
did in Week 1 and third tight end Johnny Mundt saw a season-high 17% of snaps. Week 4 was the first time all year the Vikings DIDN'T throw the ball on at least
69% of their snaps.

THIRD MAN: Last week did affirm that Addison may actually be the No. 3 wide receiver in the offense behind Justin Jefferson and K.J.
</item 44>

<item 45>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
10:32 p.m.: Penalties kill. The Broncos picked up a first down on a Russell Wilson QB sneak on 3rd & 1, but an illegal formation penalty set them back four
yards. On the ensuing 3rd down attempt, Vikings LB D.J. Wonnum brought down Wilson for a sack. Here comes the field goal unit.

End of third quarter: Vikings 17, Broncos 9

10:26 p.m.: The Vikings' turnover has put a jolt of life into the Broncos' offense. Javonte Williams rushed for 18 yards on the first play of the drive, then
Russell Wilson connected with Jerry Jeudy for 19 yards to get the wheels turning. It will be 1st & 10 from Minnesota's 21-yard line when the fourth quarter
begins.

10:21 p.m.: FUMBLE! Alexander Mattison coughed up the football on an inside handoff and it was recovered by the Broncos.
</item 45>

<item 46>
Vikings vs. Broncos live score, updates, highlights from NFL 'Sunday Night Football' game (Sporting News, 2023-11-19T23:00:04+00:00)
: Broncos legend Peyton Manning shows some love to Vikings star WR Justin Jefferson ahead of the game. Jefferson remains out due to a hamstring injury.

7:04 p.m.: Vikings starting RB Alexander Mattison is active for "Sunday Night Football," after going through concussion protocol this week.

Vikings’ RB Alexander Mattison officially active tonight vs. Broncos. — Adam Schefter (@AdamSchefter) November 19, 2023

What channel is Vikings vs. Broncos on today?

Vikings vs. Broncos will air on NBC nationally. Viewers can also stream the game on Fubo, which offers a free trial, in the U.S. and DAZN, which carries NFL
Game Pass, in Canada.

Mike Tirico (play-by-play announcer), Cris Collinsworth (analyst) and Melissa Stark (reporter) will be on the call for NBC.
</item 46>

<item 47>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
the Bears. — Adam Schefter (@AdamSchefter) November 27, 2023

What channel is Bears vs. Vikings on today?

Game: Chicago Bears vs. Minnesota Vikings

Chicago Bears vs. Minnesota Vikings Date: Monday, Nov. 27

Monday, Nov. 27 TV channel: ESPN

ESPN Live stream: ESPN+, Fubo (U.S.) | DAZN (Canada)

Bears vs. Vikings will be aired on ESPN, which has long held the broadcast rights to "Monday Night Football."

Joe Buck will lead the broadcast, serving as the game's play-by-play announcer, with Troy Aikman serving as color analyst. Lisa Salters will provide updates
from the sidelines.

Fans can also stream the game via ESPN+ or Fubo, which offers a free trial. Viewers in Canada can stream every NFL game via DAZN.
</item 47>

<item 48>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
Bears 6, Vikings 3

9:58 p.m. FIELD GOAL — A questionable play call on third down as Fields throws behind the line of scrimmage to Moore, who gets nothing. Cairo Santos is able to
extend the Bears' lead with a field goal, though.

9:56 p.m. — Fields runs right up the middle for a first down and a bit more as the Bears look to get into field goal range (or better).

9:54 p.m. — Roschon Johnson picks up a first down to keep the Bears' drive alive. He's looked impressive in spurts tonight.

9:50 p.m. — Woah! Kevin O'Connell goes for it on 4th & 7, but Hockenson only gets six yards. The play looked good, the Bears' defense looked better. It's
Chicago's ball with favorable field position.

The Bears defense comes up big with a 4th down stop
</item 48>

<item 49>
Bears vs. Vikings live score, updates, highlights from NFL 'Monday Night Football' game (Sporting News, 2023-11-27T23:32:04+00:00)
— Dobbs is nearly intercepted by Jaylon Johnson (again) on third down. The last turnover wasn't Dobbs' fault, but this one should've been a pick. The Bears'
defense is all over the Vikings tonight, and Minnesota can't get out of its own way.

9:13 p.m. — Addison, trying to make up for the drop that turned into an interception, looks like he goes for 17 yards, but replay shows his knee was clearly
down. It becomes a much smaller 4-yard gain.

9:09 p.m. — Fields comes under pressure on third down and misses D.J. Moore. He's starting to miss these receivers after a hot start. Somehow, the Vikings will
have a chance to tie this game or take a lead before halftime.

9:04 p.m. — Dobbs is picked off again!
</item 49>

<item 50>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
There isn’t a Josh Allen on the Giants or Vikings.

Minnesota in particular finds itself in an interesting spot, with Kirk Cousins approaching free agency and playing well enough, most likely, to keep the Vikings
from climbing too high in the draft order.

Advertisement

“They already gave a contract to (tight end) T.J. Hockenson, and they are going to give one to (receiver) Justin Jefferson,” an exec said. “Now, what? Are you
going into the rookie pool and taking the fourth-best quarterback in the draft? You can look like Atlanta with (Desmond) Ridder pretty quick.”

6. Two-minute drill: There were already many ways to win a game before the Dolphins invented another one.

The Dolphins were one of 223 teams since 2000 to be favored by at least 13.5 points in a regular-season or playoff game. Seventeen of those 223 teams fell
behind by 14 or more. Six of the 17 won anyway.
</item 50>
=== END ITEM id=559ff62307d3a96d ===

=== ITEM id=4b2edb45be0c7eb5 ===
Gold sentences and facts:
Sentence 0: She admits that she may have misinterpreted the evidence, but maintains that Google manipulates Search to maximise ad revenue.
  Fact 0.0: She admits that she may have misinterpreted the evidence.
  Fact 0.1: She maintains that Google manipulates Search to maximise ad revenue.
Sentence 1: Wired removed the article for not meeting its standards, but the degree to which it was shared on social media and boosted in write-ups at other outlets shows just how willing people are to accept foul play on Google’s part.
  Fact 1.0: Wired removed the article for not meeting its standards.
  Fact 1.1: The article was shared on social media to a degree that shows how willing people are to accept foul play on Google's part.
  Fact 1.2: The article was boosted in write-ups at other outlets to a degree that shows how willing people are to accept foul play on Google's part.
Sentence 2: The case, filed by Arkansas-based publisher Helena World Chronicle, argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means.
  Fact 2.0: The case was filed by Arkansas-based publisher Helena World Chronicle.
  Fact 2.1: The case argues that Google "siphons off" news publishers' content.
  Fact 2.2: The case argues that Google siphons off news publishers' readers.
  Fact 2.3: The case argues that Google siphons off news publishers' ad revenue.
  Fact 2.4: The case argues this is done through anticompetitive means.

Retrieved items:
<item 1>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The question remains, why do users prefer Google? And if the answer, as Walker says, is that Google is simply better, the question becomes whether that’s down
to its scale, its longevity, its ubiquity and all the user data it sucks up, which no other company could possibly match.

For the US, which has to prove that Google somehow broke the law to achieve the status quo, this legal case could be an uphill battle. But for the rest of us,
it offers a rare opportunity for some insight into what the tech giant does with its enormous market share. Is it still focused on being the best? Or, as has
been alleged, does it use its ubiquity to squeeze us for money even at the expense of product quality? How ‘organic’ are Google’s results? This month, Wired
posted an opinion article by lawyer and privacy advocate Megan Gray, which alleged that Google had accidentally revealed during the trial that it manipulates
people’s search queries for maximum ad revenue.
</item 1>

<item 2>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The example given was replacing a search for “children’s clothing” with “NIKOLAI-brand kidswear”. Loading Google rejected this in very strong terms, saying the
piece was misleading and inaccurate while denying ever altering search terms. Wired removed the article for not meeting its standards, but the degree to which
it was shared on social media and boosted in write-ups at other outlets shows just how willing people are to accept foul play on Google’s part. A suspicion of
privacy invasion and inappropriate data handling follows the company at all times.

Grey herself is a former vice-president at DuckDuckGo, a privacy-focused company founded explicitly to counter giants such as Google. She admits that she may
have misinterpreted the evidence, but maintains that Google manipulates Search to maximise ad revenue. So what does Google say? In a post on X, Google’s
official search liaison, Danny Sullivan, said ad systems do not affect the organic results, i.e. the list of blue links in search results that are not
sponsored.
</item 2>

<item 3>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
SGE, it argues, offers web searchers a way to seek information in a conversational mode, but ultimately keeps users in Google’s “walled garden” as it
“plagiarizes” their content. Publishers also can’t block SGE because it uses the same web crawler as Google’s general search service, GoogleBot.

Plus, it says Google’s Bard AI was trained on a dataset that included “news, magazine and digital publications,” citing both a 2023 report from the News Media
Alliance and a Washington Post article about AI training data for reference. (The Post, which worked with researchers at the Allen Institute for AI, had found
that News and Media sites were the third largest category of AI training data.)

The case points to other concerns, too, like changing AdSense rates and evidence of improper spoliation of evidence on Google’s part, by its destruction of chat
messages — an issue raised in the recent Epic Games lawsuit against Google over app store antitrust issues, which Epic won.
</item 3>

<item 4>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
“When a user searches for information on a topic, Google displays a ‘Knowledge Panel’ to the right of the search results. This panel contains a summary of
content drawn from the Knowledge Graph database,” the complaint states. “Google compiled this massive database by extracting information from Publishers’
websites — what Google calls ‘materials shared across the web’ —and from ‘open source and licensed databases,'” it says.

By 2020, the Knowledge Graph had grown to 500 billion facts about 5 billion entities. But much of the “collective intelligence” that Google tapped into was
content “misappropriated from Publishers,” the complaint alleges.

Other Google technologies, like “Featured Snippets” where Google algorithmically extracts answers from webpages, were also cited as shifting traffic away from
publishers’ websites.

More importantly, perhaps, is the suit’s tackling of how AI will impact publishers’ businesses. The problem was recently detailed in a report on Thursday by The
Wall Street Journal, which led with a shocking statistic.
</item 4>

<item 5>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
In addition to damages, the suit is asking for an injunction that would require Google to obtain consent from publishers to use their website data to train its
general artificial intelligence products including Google’s own and those of rivals. It also asks Google to allow publishers who opt out of SGE to still show up
in Google search results, among other things.

The U.S. lawsuit follows an agreement Google reached last month with the Canadian government which would see the search giant paying Canadian media for use of
their content. Under the terms of the deal, Google will provide $73.5 million (100 million Canadian dollars) every year to news organizations in the country,
with funds distributed based on the news outlets’ headcount. Negotiations with Meta are still unresolved, though Meta began blocking news in Canada in August,
in light of the pressure to pay for the content under the new Canadian law.

The case also arrives alongside the filing of the U.S.
</item 5>

<item 6>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
When online magazine The Atlantic modeled what would happen if Google integrated AI into search, it found that 75% of the time the AI would answer the user’s
query without requiring a click-through to its website, losing it traffic. This could have a major impact on publishers’ traffic going forward, as Google today
drives nearly 40% of their traffic, according to data from Similarweb.

Some publishers are now trying to get ahead of the problem. For example, Axel Springer just this week inked a deal with OpenAI to license its news for AI model
training. But overall, publishers believe they’ll lose somewhere between 20-40% of their website traffic when Google’s AI products fully roll out, The WSJ’s
report noted.

The lawsuit reiterates this concern, claiming that Google’s recent advances in AI-based search were implemented with “the goal of discouraging end-users from
visiting the websites of Class members who are part of the digital news and publishing line of commerce.”
</item 6>

<item 7>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless. People have many ways to access information and news content today
– through publishers’ websites, dedicated apps, social media platforms, print papers and more. Google links people to publishers’ websites more than 24 billion
times each month – at no cost to them.”

The complaint is available below.

Helena World Chronicle, LLC v. Google LLC and Alphabet Inc by TechCrunch on Scribd

Editor’s note: This post was updated after publication with a statement provided by Google on Friday evening.
</item 7>

<item 8>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
On October 19, Expedia’s former chief operating officer, Jeff Hurst, told the court the company’s ad fees increased tenfold from $21 million in 2015 to $290
million in 2019. And yet, Expedia’s traffic from Google did not increase. The implication was that this was due to direct competition from Google itself. Hurst
pointed out that Google began sharing its own flight and hotel data in search results in that period, according to The Seattle Times.

European antitrust fine spurs Google to beef up search engine quality

The government argued on November 10 that Google only endeavored to enhance its search engine in the European Union after it was hit by a €5 billion antitrust
fine in 2018, internal documents revealed, according to Bloomberg.

The EU’s antitrust order forced Google to offer Android phone users a screen with five search engine options to choose from, according to the DOJ.
</item 8>

<item 9>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A new class action lawsuit filed this week in the U.S. District Court in D.C. accuses Google and parent company Alphabet of anticompetitive behavior in
violation of U.S. antitrust law, the Sherman Act, and others, on behalf of news publishers. The case, filed by Arkansas-based publisher Helena World Chronicle,
argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means. It also specifically cites new AI
technologies like Google’s Search Generative Experience (SGE) and Bard AI chatbot as worsening the problem.

In the complaint, Helena World Chronicle, which owns and publishes two weekly newspapers in Arkansas, argues that Google is “starving the free press” by sharing
publishers’ content on Google, losing them “billions of dollars.”

In addition to new AI technologies, the suit points to Google’s older question-and-answer technologies, like the “Knowledge Graph” launched in May 2012, as part
of the problem.
</item 9>

<item 10>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
The case also arrives alongside the filing of the U.S. Justice Department’s lawsuit against Google for monopolizing digital ad technologies, and references the
2020 Justice Department’s civil antitrust suit over search and search advertising (which are different markets from digital ad technologies in the more recent
suit).

“The anticompetitive effects of Google’s scheme cause profound harm to competition, to consumers, to labor, and to a democratic free press,” reads an
announcement posted to the website of the law firm handling the case, Hausfeld.

“Plaintiff Helena World Chronicle, LLC invokes the Sherman Act and Clayton Act to seek class-wide monetary and injunctive relief to restore and ensure
competition for digital news and reference publishing and set up guardrails to preserve a free marketplace of ideas in the new era of artificial intelligence,”
it states.

A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless.
</item 10>
=== END ITEM id=4b2edb45be0c7eb5 ===
