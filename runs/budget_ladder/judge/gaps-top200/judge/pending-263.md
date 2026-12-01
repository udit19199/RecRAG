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

=== ITEM id=1e280662cbd342c8 ===
Gold sentences and facts:
Sentence 0: For the past two weeks, coaches across college football have been riveted by the alleged Michigan sign-stealing scheme, but inside the Big Ten, the topic has been more than just a curiosity.
  Fact 0.0: For the past two weeks, coaches across college football have been riveted by the alleged Michigan sign-stealing scheme.
  Fact 0.1: Inside the Big Ten, the alleged Michigan sign-stealing scheme has been more than just a curiosity.
Sentence 1: While it is almost impossible to quantify how much the alleged in-person scouting and sign-stealing would have helped the Wolverines over the past two seasons, it will be a tough stain to erase knowing those violations are now on the Big Ten record.
  Fact 1.0: It is almost impossible to quantify how much the alleged in-person scouting and sign-stealing would have helped the Wolverines over the past two seasons.
  Fact 1.1: The in-person scouting and sign-stealing are alleged violations.
  Fact 1.2: The alleged violations are now on the Big Ten record.
  Fact 1.3: Knowing the alleged violations are on the Big Ten record will be a tough stain to erase.

Retrieved items:
<item 1>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Will the Harbaugh-Petitti battle lead to an unsettling end for Michigan? President Santa Ono and athletic director Warde Manuel have voiced their support for
Harbaugh, but that has been more about due process than admitting to any wrongdoing.

It has thrust the Wolverines – a talented team led by J.J. McCarthy, Blake Corum and a defense that allows 7.5 points per game – into a villain role, complete
with visits from Ric Flair. That only works when you are winning. One loss, and all this could unravel, and the Terps and Buckeyes still remain on the schedule.

Will a national championship outweigh the stain on their reputation? The answer is almost always yes for the fans, but the program might feel a different
long-term result.
</item 1>

<item 2>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
The last time a team was relying on a third-string quarterback heading into the College Football Playoff — Ohio State in the inaugural season of the four-team
field — won the national title.

The difference between those Buckeyes and this Florida State team was that Ohio State won the Big Ten title game that year 59-0. Florida State was in a close
game with Louisville that was, quite frankly, not an enjoyable watch for people who love the excitement of big-time offense. Perception, wrongly, became
reality.

“Florida State is a different team,” CFP committee chair Boo Corrigan said after the field was revealed. “You look at who they are as a team without Jordan
Travis — they are a different team.”

Advertisement

That’s a well-informed opinion that’s probably true. It, however, is not a fact. You could make the case that Florida State is so good that it won a Power 5
conference championship game with a true freshman quarterback.
</item 2>

<item 3>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
Players would bang on them, often using bats, with different rhythms signifying different pitches. Of course, they couldn’t do it at each home game, nor did
they try. But whatever sorcery Houston had been practicing that year, it did the trick. It worked like a charm, and the Astros had their first World Series
trophy in a long history.

How Did MLB React to It? What Punishment Did It Hand Down?

Not well. No one likes being taken for a fool and what the Astros had done undermined everything the league stood for. Fair play was the holy grail, yet the
team had tread on it heartlessly. Fans were livid, although they didn’t get to let out their frustration until 2021.

MLB, for its part, tried to curb the situation as best as it could. In two months, the league investigated “68 people, including 23 Astros players, and collect
more than 76,000 emails,” according to The Athletic.
</item 3>

<item 4>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
On the field, Michigan is in the midst of what could be a historic season. Off the field, the the focus has rarely been on the team's success.

An investigation into Michigan's alleged sign-stealing scheme, centered on now-fired staffer Connor Stalions, continues to evolve by the hour, with one update
after another adding another wrinkle to the saga that began in October. The Big Ten suspended coach Jim Harbaugh for three games on Friday with the team on a
plane en route to Penn State, and although Michigan had hoped to block the suspension, the Wolverines will be without their coach on the sidelines in Happy
Valley.

The Sporting News is tracking the latest updates from the Michigan sign-stealing scandal. Follow along with the newest developments below.

MORE ON MICHIGAN SIGN-STEALING:

Michigan sign-stealing scandal updates

Friday, Nov.
</item 4>

<item 5>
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
</item 5>

<item 6>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
12

U-M president praises Wolverines for handling 'challenges and adversity'

The day after the Penn State win, University of Michigan President Santa Ono posted on social media, praising the team's ability to "respond to any challenge
head on with a conviction to do better and to emerge even stronger."

Countless members of the University of Michigan family have reached out to me over the weekend and I wanted to express my appreciation. Like any community, we
face our share of challenges and adversity. There have been many such moments in our history. But as our team showed so… — Santa Ono (@SantaJOno) November 12,
2023

The post drew immediate and extensive blowback on social media and beyond, as observers questioned Ono's tone with Michigan in the midst of a self-inflicted
controversy.

Saturday, Nov. 11

Warde Manuel issues strong statement against Big Ten

Michigan athletic director Warde Manuel did not mince words in a statement on the Big Ten's suspension of Harbaugh.
</item 6>

<item 7>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
But will these tactics help?

ADVERTISEMENT Article continues below this ad

WATCH THIS STORY – Counting Down the Most Infamous Instances of Athletes Caught Cheating on Live Television

2017 is still fresh in most fans’ minds. The Astros are now in their seventh straight postseason and may make a repeat trip to the Fall Classic. However, the
stain of their past mistakes will likely always haunt them.
</item 7>

<item 8>
Point Spread Betting - What is a Point Spread Bet? (Sporting News, 2023-11-01T22:50:52+00:00)
Moreover, information and public perception play a role. If a piece of news or a prevailing sentiment starts to gain traction about a particular team's
increased chances of winning, this can influence how people bet, leading sportsbooks to adjust their lines accordingly.

Point spread odds can and do change based on a combination of actual betting patterns, unexpected events, and shifts in public perception. Savvy bettors keep a
close eye on these line moves, as they can offer insights into where the value lies in a particular bet.
</item 8>

<item 9>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
pic.twitter.com/Qm9iehYVTR — Pete Thamel (@PeteThamel) November 11, 2023

Harbaugh will not be on the sidelines vs. Penn State

Michigan filed a temporary restraining order against the Big Ten on Friday night, hoping to block Harbaugh's suspension. But there will not be a ruling before
the Wolverines' game vs. Penn State, with the hearing scheduled for Friday, Nov. 17.

No ruling on Michigan’s TRO filing today, so Jim Harbaugh will not coach vs. Penn State.



Statement from the school: “We look forward to presenting our case next week where we intend to demonstrate that the Big Ten has not acted legally or fairly.”
</item 9>

<item 10>
Michigan State hires Jonathan Smith: Oregon State coach leaves alma mater to take over Spartans job (CBSSports.com, 2023-11-25T23:12:10+00:00)
"He's been a part of championship staffs, coached in the College Football Playoff, and understands what's required to be successful at the highest level,
learning from some of the game's most successful coaches.

"On the field, his teams are tough and physical, yet innovative. This year, Oregon State has controlled the line of scrimmage on both sides of the ball, ranking
among the nation's leaders in both rushing offense and rushing defense. He's shown not only the ability to recruit talented student-athletes who fit his system,
but also to develop and maximize players once they're in the program."

Smith, a former quarterback for the Beavers from 1998-2001, exits Oregon State with a 34-35 overall mark as coach, including a 1-1 record in bowl games, as he
now joins the Big Ten coaching ranks.
</item 10>

<item 11>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
📸 - The official VAR image, offside! No 2-0! pic.twitter.com/Md6DIzmAVe — 𝐀𝐅𝐂 𝐀𝐉𝐀𝐗 💎 (@TheEuropeanLad) November 6, 2023

Destiny Udogie escapes red card for bad tackle

Tottenham were lucky to remain with 11 players in the 18th minute, as Destiny Udogie went in with a horrible two-footed tackle on Raheem Sterling out wide.

Udogie would see yellow initially from Michael Oliver, but there was a subsequent VAR check to review for a possible red card, and for good reason. Udogie's
tackle was extremely dangerous, as he lunged in with a leg-breaker.

Ultimately, the Tottenham defender would escape without further punishment for one reason: he missed.
</item 11>

<item 12>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 12>

<item 13>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
But telling your side of the story opens you to a great many questions you might not want to answer on cross-examination. I have watched a lot of crosses. This
was the nastiest I think I’ve ever seen.

The charges in this case hinge on conspiracy and intentional deceit. Just losing $8 billion is not a crime, though it is very embarrassing. (Even losing $900
million is very embarrassing because people will make jokes about it forever!) But if Bankman-Fried lied to customers and lenders about what he was doing and
how safe FTX was, that’s a crime.

Establishing that would have been enough, but Sassoon also managed to get in some flourishes about Bankman-Fried’s relationships to Bahamian power. For
instance, she asked him if he’d made comments about paying off the Bahamian national debt. (You will be shocked, shocked to discover he didn’t recall.)
</item 13>

<item 14>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Especially when you face a defensive coordinator who says, ‘You show me you can beat me throwing the ball outside the numbers — best of luck, and to do that,
you are going to have to take a five-step drop and I’m going to have Myles Garrett chasing you every play.'”

Advertisement

• Kansas City Chiefs: Is the explosive passing game gone for good?

What I think: The Chiefs have never scored less per game on offense through six games or a full season since Patrick Mahomes became their quarterback. They have
also never enjoyed larger average point differentials (9.8 per game), because their defense is so much better. I think the pass offense will become slightly
more explosive as Mahomes gets reps with his receivers, but I’m not expecting a huge shift.

The Chiefs are averaging 9.5 plays per touchdown drive when starting at least 70 yards from the opponent’s goal line, per TruMedia.
</item 14>

<item 15>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
Corum flashed Zinter's number "65" with his hands. From there, the Wolverines handled business for a third straight year in The Game in a 30-24 victory.

MORE: Corum gives tribute to teammate after key touchdown

Michigan tops Ohio State again

Michigan (12-0) beat Ohio State (11-1) for the third straight season. Corum, who missed last year's 45-23 victory against the Buckeyes because of a knee injury,
could feel Zinter's pain.

"Zak's my guy," Corum said. "He's another guy that came back for unfinished business. That's why he came back. Seeing him go down and hurt, it was very
emotional seeing what he was going through. We came together, and we knew we had to do it for him. The very next play, 'Boom.'"

Boom, indeed. This Michigan story is far from over.

It will continue at least into the Big Ten championship game against No.
</item 15>

<item 16>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
Is the new media rights deal a game-changer for NASCAR?

ADVERTISEMENT Article continues below this ad

Just a couple of days back, NASCAR finalized a $7.7 billion deal with Fox Sports, NBC, Amazon, and Warner Bros. Discovery. With such a lucrative deal securing
seven years of revenue, surely it seems like a lot of money. But is that really the case?

NASCAR secured almost a 40% increase over their current media rights deal yet there’s something that doesn’t fit perfectly. Sports Business Journal journalist
Adam Stern recently cleared a few things out when he attended the Dirty Mo Live podcast. With the Cup Series already facing a 5% drop in viewership this year,
Stern discussed how the new deal could impact the ratings.

At first, the renowned journalist explained how the sanctioning body would have loved to stay with Fox Sports and NBC. However, given that it would have most
likely resulted in less money, NASCAR opted to explore other options.
</item 16>

<item 17>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“The Taylor Swift and Travis Kelce news has been a pop cultural moment we’ve leaned into in real time, as it’s an intersection of sport and entertainment, and
we’ve seen an incredible amount of positivity around the sport.”

“The vast majority of our content has remained focused on the game, our players and variety of other initiatives, including our Toy Story Funday Football
alt-cast, the international games and more,” they continued.
</item 17>

<item 18>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
In the CFP, Florida State would have gotten second-string quarterback Tate Rodemaker back with a month to prepare for a semifinal game.

Florida State was robbed.

And its head coach didn’t hide his disappointment.

“I am disgusted and infuriated with the committee’s decision today to have what was earned on the field taken away because a small group of people decided they
knew better than the results of the games,” Mike Norvell said in a statement. “What is the point of playing games?”

As difficult as it would have been, the right thing for the committee to do would have been to leave Alabama out. Most of us know in our gut that the Crimson
Tide — the most talented team, on paper, in the sport — are one of the four best teams. Alabama is certainly equipped to win the whole thing.

But Alabama — like peers Georgia and Ohio State, teams with a wealth of raw talent on their rosters — lost a game (at home). Better teams have been left out in
the past than this Alabama team because losses had consequences.
</item 18>

<item 19>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Michigan players and coaches arrive. No Jim Harbaugh on the bus. pic.twitter.com/wnGzqAxwcp — Adam Rittenberg (@ESPNRittenberg) November 11, 2023

Michigan offensive coordinator Sherrone Moore will serve as acting head coach if Harbaugh is not available.

Friday, Nov. 10

Michigan files temporary restraining order against the Big Ten

In an effort to delay Harbaugh's suspension, the university filed a temporary restraining order in Washtenaw County Trial Court on Friday night. If granted, the
suspension would be delayed, but the clock is ticking before the Wolverines' game vs. Penn State on Saturday.

Michigan's temporary restraining order request has been filed.



Plaintiffs: Jim Harbaugh, U-M regents

Defendants: Big Ten, Tony Petitti



Judicial officer: Timothy P. Connors
</item 19>

<item 20>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Will Harbaugh finally take the parachute to the NFL? Those are questions bound to come up at the end of the 2023 season.

BENDER: Michigan will need Jim Harbaugh against Ohio State

Big Ten

This is the fourth football scandal in less than a calendar year.

Three former Iowa football players and a student manager were charged in an illegal sports wagering scandal. Several student-athletes face allegations of
placing bets on games in which they played in. Northwestern coach Pat Fitzgerald was fired on July 10 after a hazing investigation into the program. Fitzgerald
is suing the university for wrongful termination. Michigan State fired Mel Tucker on Sept. 27 after allegations of sexual misconduct from Brenda Tracy, a
speaker on sexual assault awareness.

Now, Michigan has a scandal on the field, and they countered with allegations that Ohio State and Rutgers leaked Michigan's signs to Purdue in last year's Big
Ten championship game.
</item 20>

<item 21>
Alcoholism, Ayahuasca and the Enlightenment of an N.F.L. Player (The New York Times, 2023-12-15T21:32:52+00:00)
“I’m not playing the best that I’ve played in my career. There are probably two plays I really want back. But I’m doing a lot. And in a very deep sense, I
absolutely love that I’m entrusted with doing as much as I’m doing on this defense.”

Ayahuasca gifted him in another way — with perspective.

Ego is a powerful force in professional athletes. It helps them ascend and often hastens their downfalls. In previous seasons, Poyer believes his responses to
successes and failures were too ego-driven. Football was him — he has an NFL logo tattooed on his left shoulder — and he was football.

Advertisement

Not anymore.

“We still have games left that I’m excited about, but I knew some way, somehow, this universe was going to test me this year,” he says. “We lost DaQuan Jones,
Matt Milano and Tre’Davious White for the season. It’s hard. This s— is hard.
</item 21>

<item 22>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
I did this for you, for this university, the president, our AD. We've got the best players, best university, and the best alumni in the country. I love these
guys. These f------ guys right here. These guys right here. These guys did it."

MORE: Sherrone Moore gives tearful interview after Penn State win

Whoa, let's add the FCC standards to the Wolverines' list of potential violations. If Michigan (10-0, 7-0 Big Ten) was not the college football heel heading
into the final two weeks of the regular season, then they are public enemy No. 1 now. It might be “Michigan vs. Everybody,” and everybody has the same question.

Will Harbaugh be on the field before the end of the regular season?
</item 22>

<item 23>
Gio Reyna looks good in start for USMNT vs. Germany, but those involved in the finish are punished in 3-1 defeat (Sporting News, 2023-10-14T23:41:07+00:00)
So many national team fans sided with Reyna during the controversy that developed as the team competed at last winter's World Cup. They got what they argued for
in this game, but not what they wished.
</item 23>

<item 24>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
Prosecutor Danielle Sassoon had run an effective direct examination, creating an easy-to-follow narrative. By contrast, Cohen appeared to be bumbling around,
taking up one topic only to abruptly pivot. Sure, we’re still in the prosecution’s case, but Cohen had all night to prepare his lines of questioning.

Apparently, Alameda had a problem with retaining accountants

We established that Bankman-Fried had a much larger appetite for risk than Ellison. I thought perhaps it might be building to something, but this line of
questioning was quickly dropped. We established that Bankman-Fried and Ellison reacted differently to stress, and that they also had different approaches to
media: namely, that Ellison avoided it while Bankman-Fried sought it out. Okay?

We discovered that there was one accountant at Alameda in 2021, and two more junior accountants were hired in 2022. Apparently, Alameda had a problem with
retaining accountants, which didn’t surprise me much; CEOs generally don’t do the balance sheets for their companies.
</item 24>

<item 25>
Is Kevin Durant the Most Disrespected Superstar in the History of NBA? (Essentially Sports, 2023-12-01T20:46:09+00:00)
ADVERTISEMENT Article continues below this ad

The decision that tainted Durant’s legacy

In the 2016 Western Conference finals, KD-Russ led OKC Thunder faced off against 73-9 Warriors. After swiftly securing a 3-1 series lead, the Thunder seemed
poised for an NBA Finals appearance. However, the Warriors orchestrated a remarkable comeback, ultimately winning the series in seven games. This meant that
Durant would go trophy-less for another season.

ADVERTISEMENT Article continues below this ad

In the 2016 offseason, Durant made a pivotal decision to join the very team that had defeated him in the finals. This move had profound consequences, leading to
a shift in public opinion, with many labeling him as a “snake” and “spineless.” While Durant achieved the success he craved for in the Bay Area, his decision to
join the Warriors has permanently cast a shadow on his legacy.

Watch this Story: How Michael Jordan Comparisons Hampered Multiple MVPs for Lebron James: Gilbert Arenas Explains
</item 25>

<item 26>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
However, the primary difference is Michigan is accused of using in-person scouting, which has been prohibited under NCAA rules for nearly 30 years, to acquire
its information.

Monday, Nov. 6

No connection between Buckeyes coach, Michigan investigation

Ohio State coach Ryan Day and his family have no connection to the Big Ten and NCAA investigations into Michigan, Yahoo Sports reported.

A report emerged over the weekend indicating Day may have had some involvement in the probe into the Buckeyes' arch-rivals, but the NCAA told the Big Ten there
are no ties that it knows of between the Ohio State coach and the investigation.

NCAA shares findings with Big Ten as Harbaugh suspension looms

Yahoo Sports reported Monday that the NCAA shared its investigation findings with the Big Ten, noting that the findings "do not connect the in-person scouting
and recording of opponents’ sidelines to Harbaugh."

Still, the conference is considering a suspension for Harbaugh and could hand down punishments before the end of the week.
</item 26>

<item 27>
College Bowl Odds, Spreads, Money Lines and Totals - NCAAF 2023 Bowl Season (Sporting News, 2023-12-15T20:37:00+00:00)
Michigan

The game will take place at the Rose Bowl in Pasadena, CA. Kickoff is scheduled for 5 p.m. ET and the game will be broadcast on ESPN.

For more on the opening lines for the Rose Bowl click here! Interested in Touchdown props? Click here!

Allstate Sugar Bowl: Texas vs. Washington

The game will take place at the Caesars Superdome in New Orleans, LA. Kickoff is scheduled for 8:45 p.m. ET and the game will be broadcast on ESPN.

For more on the Sugar Bowl opening lines click here! For more on Sugar Bowl TD props click here!

College Football Playoff National Championship odds

Here are the latest odds to win the college football national title. If you see odds you like, click them to visit the corresponding sportsbook, open an
account, and start betting.

What bets can I make on the CFP and bowl games?
</item 27>

<item 28>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
But the hornet’s nest wasn’t broken open until next year, when The Athletic‘s Ken Rosenthal and Evan Drellich reported on it. After that, all hell broke loose.

What Is Sign Stealing and How Did the Astros Manage to Do It?

Powers of observation are as strong a skill as pitching or hitting and they’re perfectly legal in baseball. A batter can sometimes figure out from a pitcher’s
unconscious movements, or ‘tells’, what kind of ball is coming their way. At any given moment, non-verbal signs are flying around between a dugout and the field
as a way for the players to communicate with a manager or coach. But as long as it’s done without extra help, this sign stealing is, in fact, allowed. What
Houston did was not.

The Stros installed cameras in center field at Minute Maid Park to record the opposing team’s catcher and pitcher’s signs. Cameras in a ballpark are ideally for
challenging calls, but what was one more purpose?
</item 28>

<item 29>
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
</item 29>

<item 30>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
The Big Ten announced Michigan coach Jim Harbaugh will be prohibited from coaching on the sideline for the remainder of the regular season.

At least, in theory. The Friday ruling is the next chapter in an NCAA investigation into Michigan for in-person scouting and sign stealing in a scandal that led
to the resignation of staffer Connor Stallions on Nov. 3. Harbaugh will be allowed to coach during the week but will not be able to be on the sideline. Michigan
did not get a ruling on a temporary restraining order ahead of the showdown against No. 10 Penn State.

The Wolverines still won 24-15 under interim coach Sherrone Moore, but the fallout from the scandal continues to have a far-reaching impact on the Big Ten,
Michigan and college football beyond this year's College Football Playoff race.

A look at the winners and losers from the scandal to date:

Michigan scandal winners and losers

Winners

Tony Petitti

Petitti certainly did not hit Michigan with a "slap on the wrist."
</item 30>

<item 31>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
The defense, so far, has managed to do almost nothing in response. I don’t know if Cohen and Everdell have bad facts, a bad client, or are simply untalented
themselves (or some combination of all three?). But I do know that I haven’t yet seen any good reason to doubt the very convincing story I’m hearing from the
prosecution.
</item 31>

<item 32>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
For the past two weeks, coaches across college football have been riveted by the alleged Michigan sign-stealing scheme, but inside the Big Ten, the topic has
been more than just a curiosity. On Wednesday’s Big Ten coaches video call with commissioner Tony Petitti, and after Jim Harbaugh left the call, that
frustration was voiced loud and clear, according to conference coaches, who said they don’t feel like the new Big Ten commissioner is “motivated” to do anything
about the Wolverines.

Advertisement

“There is just a ton of frustration,” a Big Ten coach told The Athletic on Thursday morning. “Look at Jim Harbaugh’s record before this started. The guy was on
the hot seat before 2021, and now he’s like the king of college football. … No doubt this all has had a profound effect.
</item 32>

<item 33>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
They also seemed invigorated for Jonathan Gannon on defense and special teams. Look for the Cardinals to finish strong and play a whole lot of spoiler.

30. New England Patriots 2-8 (28)

The Patriots tried to win a game by hiding Mac Jones and their quarterbacks in general. They almost pulled it off with the running game dominating and
short-handed defense making a lot of plays, but they didn't see the results in Germany ahead of a tough bye for Bill Belichick.

31. New York Giants 2-8 (30)

The Giants can just flush away this season without Daniel Jones and Tyrod Taylor. The injuries go to their offense early and remained relentless, and now their
defense is falling apart, too. The question is, will Brian Daboll get a massive mulligan after his rookie playoff leadership?

32.
</item 33>

<item 34>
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
</item 34>

<item 35>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
The Coomissioner’s Trophy was still legitimate in the eyes of, well, the Commissioner.

“Cheaters” Houston Astros Suddenly Gain Momentum as College Baseball Team Stirs Up Controversial Trash Can Past Along With Thousands

By the time the controversy was uncovered, the Astros were well into establishing a streak of successful years. Manfred called the process of stripping the Fall
Classic title “difficult and impractical.” Already unpopular among the masses, he made things worse for himself when he called the trophy a “piece of metal.”
Although he apologized later, the team kept the championship victory.

Why Were the Players Not Penalized?

It was an arduous process, investigating an entire organization. While the players were undoubtedly the ones who had put the tactics into play, the Astros staff
suffered the heaviest consequences. The ballplayers were instead granted full immunity in exchange for cooperating with the investigation. Indeed, who would
refuse such an offer?
</item 35>

<item 36>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
Tan, who received a copy of the email, explained: “She wrote this long letter accusing me of sexually harassing her, forcing her to be a lesbian.” S. signed
with her full name. A similar email also arrived at the Title IX office of George Mason University: “My name is [S.] and I’m not a student nor have I ever been
one at George Mason. I’m writing to you today regarding one of your employees, Janani Umamaheswar of criminology, at the university and their sexually harassing
behavior towards me online on twitter.” The letter continued: “She has called me a lesbian, and has recommended that I have sexual relationships with women.” So
far, the Title IX offices, departments, and administrators at Tan, Umamaheswar, and Sinha’s schools have been responsive and understanding about their
experiences with their harassment. But all three professors also know the potential threats reach beyond their campuses.
</item 36>

<item 37>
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
</item 37>

<item 38>
Line Shopping in Sports Betting - How to Find the Best Odds (Sporting News, 2023-11-06T22:21:05+00:00)
Sportsbooks want even betting so much that they’ll move a line or change the odds to draw more bets to the other side to get it that way.

That’s when you’ll see a difference between the lines and odds. Every sportsbook jumps on board when a line moves or odds change for a legitimate reason, like
an injury or roster move. It’ll be difficult for you to find value in that case.

But when a line moves or odds change because of betting patterns, only the sportsbook that saw the betting makes the change. That’s your opportunity right
there.

Line shopping is a tool to help you spot changes due to betting patterns. Then, you can simply take advantage of movement in a line or changes in the odds.

Choose a side, shop around at online sportsbooks, compare the lines and odds, and then pounce when you find one that has something different and more favorable
to your viewpoint.

See more: What is a parlay bet?
</item 38>

<item 39>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Although the Big Ten has closed its investigation, we are continuing to cooperate with the NCAA as it moves forward with its ongoing investigation. Consistent
with our commitment to integrity, we will continue to take the appropriate actions, including disciplinary measures, based on information we obtain. Earlier
today, Michigan Athletics relieved Chris Partridge of his duties as a member of the Michigan Football staff. Due to employee privacy laws, we are unable to
comment further."

Because Michigan and Harbaugh on Thursday dropped their litigation against the Big Ten, he will not be on Michigan's sideline this week against Maryland and
next week against Ohio State to end the regular season.

Former Wolverines assistant and Harbaugh confidant Biff Poggi on Friday offered his former boss an invitation. Poggi, in his first year as Charlotte's head
coach, asked Harbaugh to join the 49ers for their games vs. Rice on Saturday and at South Florida on Nov. 25.
</item 39>

<item 40>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
The Big Ten said it would monitor the NCAA’s investigation into Michigan.

Advertisement

“The Big Ten is so much more powerful than the NCAA,” that third Big Ten coach said. “Why are you just sitting back and doing nothing about this? The Big Ten
can’t pound its chest for the last 30 years about how it does the right thing ethically (when other conferences like the SEC won’t) and then have this go on. If
this were a team in the bottom half of the Big Ten, would this be handled in the same way?

“When a running back gets hurt against Michigan because they knew exactly what play was coming, will that kid and his family have the ability to sue the Big
Ten?”

The NCAA investigation is ongoing, a process that typically moves slowly, which makes it difficult to imagine it will reach a resolution by the time the
postseason begins.
</item 40>

<item 41>
Point Spread Betting - What is a Point Spread Bet? (Sporting News, 2023-11-01T22:50:52+00:00)
In a secondary definition that distinguishes between betting “with the spread” or “against the spread,” the latter term means you’re betting on the underdog.

What does ‘covering the spread’ mean?

Covering the spread means that a team has surpassed the expectations set by the point spread and, thus, won the bet.

For the favorite, it means they won by more than the specified number of points. For the underdog, it means they either won outright or lost by fewer points
than the specified spread.

How do point spread odds work?

Alongside point spread bets, the odds will indicate the potential payout relative to the wagered amount. These odds are typically close to even because the
point spread is designed to level the playing field between two teams.

The odds can be presented in various formats, such as American (e.g., -110 or +110), Decimal (e.g., 1.91), and Fractional (e.g., 10/11), each providing a
different way to express the same potential payout.

Do point spread odds change?
</item 41>

<item 42>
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
</item 42>

<item 43>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
I think your mind is playing tricks on you…And it’s not like I think you’re crazy because when I spend time with you you’re totally normal and you’re you. But
specifically this ordeal seems crazy. It worries me… I honestly don’t see what you’re talking about. All I see is mundane posts.” By November 2022, just as
Sinha had predicted after monitoring her tweet storm, S.’s letters arrived at the Title IX offices of Vassar and George Mason, though Sinha’s campus, Hofstra,
did not receive anything, as far as he knows. Ever since Tan warned Vassar about S. earlier that spring, school officials had blocked her email in the system.
Still, Tan had reached out to her department head and the campus investigator again: “You might get something from her in the next couple of days. Be on the
lookout for it.” S. managed to circumvent Vassar’s digital barriers using the online form on the school’s Title IX page.
</item 43>

<item 44>
Everton players and fans will be fired up by points penalty, asserts Sean Dyche (The Guardian, 2023-11-24T22:30:32+00:00)
I think they can sense it again. That’s what I think. I think they sense we are getting back to an earthiness, a determined Everton group of players who will
really have a go.”

Dyche declined to comment on the implications of Everton’s punishment for Manchester City, who have been charged with 115 financial breaches by the Premier
League, and deny any wrongdoing, and Chelsea, who are also under investigation by the football authorities.
</item 44>

<item 45>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
Luhnow’s phone showed signs of deleted information. Jan. 13, 2020, was when MLB suspended the disgraced GM and the skipper for the 2020 season. Only for Jim
Crane to fire both a few hours later. But for many, the solution was severely lacking.

Why Were the Astros Allowed to Keep Their World Series Trophy?

In the words of MLB Commissioner Robert Manfred, “Once you go down that road of changing what happens on the field, I just don’t know how you decide where you
stop.” While many thought taking away the World Series win, essentially nullifying 2017, was the best way to move forward, MLB thought otherwise. The
Coomissioner’s Trophy was still legitimate in the eyes of, well, the Commissioner.
</item 45>

<item 46>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
The Big Ten does have the ability to act under its sportsmanship policy, but that doesn’t mean that it would want to act quickly or decisively before the NCAA
completes its entire investigation and allows Michigan a chance to respond to its findings.

This is an unprecedented situation; whatever Petitti decides to do (or not do) will set a precedent. The Big Ten itself doesn’t have investigators, so it needs
to rely upon the NCAA to do that part — and to determine who else was involved in the alleged scouting scheme. It’s not clear exactly what the coaches would
want the league to do to punish Michigan; banning the team from competing in the Big Ten championship, for example, would harm players who had nothing to do
with the sign-stealing apparatus.

A source briefed on the coaches’ call said Big Ten coaches are concerned about whether Michigan “should represent the Big Ten.”

“No matter what happens, if Michigan continues to move forward, the clouds will follow,” the source said.
</item 46>

<item 47>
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
</item 47>

<item 48>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
OFFICIAL: Jim Harbaugh suspended for the remaining three regular season games.



"Michigan has been found in violation of the Big Ten Sportsmanship Policy for conducting an impermissible, in-person scouting operation over multiple years..."
https://t.co/htnUkshmnF — Chris Vannini (@ChrisVannini) November 10, 2023

Jim Harbaugh joins Michigan for trip to State College

According to the sleuths on the ground in Ann Arbor, Harbaugh is on the team bus and heading to the airport with his team as Michigan awaits word on a potential
suspension.

Jim Harbaugh boarding the bus pic.twitter.com/CWBJbwEEhi — Austin Meek (@byAustinMeek) November 10, 2023

Michigan still awaiting word from Big Ten

According to ESPN's Adam Rittenberg, Michigan still hasn't heard about an impending punishment from the Big Ten as its 1 p.m. ET flight looms.
</item 48>

<item 49>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
To know exactly what the other team is doing, Michigan might as well have been playing with 15 guys on the field,” he said. “What’s the message the Big Ten is
sending now by doing nothing? Win now, pay later? We might as well just send people to (scout) their practices and their games. It doesn’t encourage anybody to
follow the rules. It’s just telling them to do the opposite and say, f— it.”

GO DEEPER Michigan should be punished, say 94% of CFB coaches in our poll. What else did it reveal?

The NCAA is investigating Michigan’s football program amid allegations that the Wolverines used illegal in-person scouting and the recording of signals to steal
signs this season. Ahead of the Michigan-Michigan State game on Oct. 21, the Big Ten approached MSU and said it was made aware of “credible evidence” regarding
the sign-stealing allegations. The Big Ten said it would monitor the NCAA’s investigation into Michigan.
</item 49>

<item 50>
Michigan State hires Jonathan Smith: Oregon State coach leaves alma mater to take over Spartans job (CBSSports.com, 2023-11-25T23:12:10+00:00)
Michigan State has hired Jonathan Smith as its next football coach, the school announced on Saturday. Smith, 44, has spent the past six seasons as coach at
Oregon State where he's guided the Beavers to 18 wins over the past two seasons, including a 10-3 mark and No. 17 finish in the AP Top 25 during a 2022 campaign
that earned him Pac-12 Coach of the Year honors.

Smith was among the initial pool of candidates linked to the Michigan State opening after the Spartans fired fourth-year coach Mel Tucker with cause midseason
amid sexual harassment allegations. Smith later emerged as the leading candidate to replace Tucker during the final week of the regular season, which saw Oregon
State suffer a 31-7 loss at rival Oregon.

"Jonathan has a proven track record of success, building the Oregon State program from the ground up by implementing a plan resulting in sustained historic
success for the Beavers," said Michigan State athletic director Alan Haller in announcing the hire.
</item 50>

<item 51>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
We have to wait for the news, but a suspension is certainly on the table. — Heather Dinich (@CFBHeather) November 10, 2023

If it’s more than 2 games or $10k, the Big Ten will need special permission from an executive board composed of league reps https://t.co/6Z7jb2zqH4 — Heather
Dinich (@CFBHeather) November 10, 2023

Punishment expected on Friday

The college football world will wait with bated breath on Friday as it awaits what Michigan and Jim Harbaugh will face from the Big Ten. ESPN's Heather Dinich
reported the punishment is expected to be announced early Friday afternoon. She noted the team is leaving for State College at 1 p.m. CT for the Penn State game
on Saturday.

sources indicate a Big Ten response is coming early this afternoon.
</item 51>

<item 52>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
Win and it goes away. Period."

The incident elicited a response from the Baseball Writers Association of American (BBWAA), which defended Mintz, a BBWAA member.

"For the record, Jake is a BBWAA member in good standing and has earned the right to be credentialed through his hard work and quality baseball coverage," the
BBWAA wrote in the statement. "To assert otherwise, in vulgar terms, is both unprofessional and unacceptable. The BBWAA is deeply troubled that the league's own
network would permit the disparaging of one of our members in this fashion. Scrutinizing our work is part of the territory but comments such as these should
have no place on MLBN."

Following the backlash to her comments, Rizzo apologized on "High Heat" to Mintz and the BBWAA. She said her comments were "completely inappropriate, it was
inaccurate and it was beyond unprofessional.
</item 52>

<item 53>
Moneyline Betting - What is the Moneyline and How Does it Work? (Sporting News, 2023-11-01T21:25:48+00:00)
Most listings on the best online sports betting sites predominantly use American Odds.

American Odds

You'll usually see these displayed as either a negative (-) or positive (+) number, symbolizing different implications in the betting world.

The negative numbers might seem a bit perplexing at first. They point to the team, player, or option considered the favorite to win.

This number can also represent wagers that are less than even money. Essentially, the negative figure tells you how much you need to bet to earn a profit of
$100. We'll clarify with an example shortly.

Conversely, positive odds signal the underdog in the betting scenario or bets that offer more than even money. This figure shows how much profit you'll make on
a $100 wager.

To illustrate with a moneyline bet: Imagine on a top NFL betting site the New England Patriots are listed as -110 favorites, while the New York Jets stand at
+250.

You decide to back the favorite and bet $110 on the Pats.
</item 53>

<item 54>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
Earlier this week, Central Michigan said it is investigating whether suspended Michigan staffer Connor Stalions was on the CMU sideline during the Chippewas’
Sept. 1 game at Michigan State. Screenshots of a person who looks similar to Stalions began circulating online Monday night, and The Athletic obtained more
photos of the person on the sideline Tuesday.

Central Michigan is investigating if the person on the right here is Connor Stalions on the CMU sideline at Michigan State earlier this season. AD Amy Folan:
“We became aware of these photos late yesterday and we are in the process of determining the facts surrounding them." pic.twitter.com/ncazAghBbS — Chris Vannini
(@ChrisVannini) October 31, 2023

Stalions, who was suspended with pay by Michigan on Oct. 20, is at the center of the NCAA’s investigation into the alleged scouting and sign-stealing scheme.
</item 54>

<item 55>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
“We went through and made sure we asked all the questions and got our compliance people involved. None of that came back at all. I can answer very strongly that
that did not happen.”

Michigan submits response to Big Ten

In the latest step toward a resolution, Michigan has submitted its response to the Big Ten's notice of discipline. ESPN reported earlier Wednesday that no
ruling from the conference is expected until Thursday, as the Big Ten is planning to "take time to absorb" what Michigan has to say.

Michigan has sent its response to the Big Ten, a school official tells ESPN. Commissioner Tony Petitti now must decide how to proceed with potential discipline.
— Adam Rittenberg (@ESPNRittenberg) November 8, 2023

Yahoo Sports obtained a copy of the 10-page letter sent by Michigan to the Big Ten.
</item 55>

<item 56>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
The accusations, like the Rate My Professors posts, were baseless. But they blindsided Umamaheswar anyway. As the news sunk in, Umamaheswar and Sinha learned
that the other two accused professors from Southern Connecticut had separately filed police reports against S. for harassment. Umamaheswar decided against doing
so herself. She was, after all, a professor who studied the law, social inequality, and incarceration. To her, this was probably someone struggling with mental
health issues, and Umamaheswar knew how the legal system might treat her. Instead of seeking punishment, she just hoped the situation would just go away.
Southern Connecticut State administrators from four separate university offices investigated the allegations and harassment claims involving all of the
professors, as did the police department. After two trying months, they dismissed S.’s claims about Umamaheswar, deeming them “factually incorrect, disparaging”
and “legally actionable.” A relief.
</item 56>

<item 57>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
My department, program directors, and our humanities dean supported and backed me when I raised worries. But when other officials got involved, including the
school police, the counseling center, and a campus dean, I was made to feel like I was being an alarmist. My own self-doubt crept in at first, and I found
myself asking: Had I been too nice to this person? To make him falsely assume there was some romantic connection? “I don’t find him scary,” one campus official
working on the case said. Instead, I was informed we would make a plan to help this individual graduate. My teaching assistant and I endured and kept up
instruction. Though he was not allowed to attend class in person, I spent those weeks checking door locks and plotting how I might handle an attack on my class
— an agonizing mental exercise for a journalist who has also covered the immediate aftermath of college massacres, such as the one that killed 32 people at
Virginia Tech in 2007.
</item 57>

<item 58>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Rice on Saturday and at South Florida on Nov. 25.

I am extending an open invitation to Jim Harbaugh to join me on the sidelines for the next two Charlotte football games. It would be my honor to stand next to
you again as we did for three years — Biff poggi (@BiffPoggi) November 17, 2023

Thursday, Nov. 16

Michigan accepts Harbaugh's three-game suspension

Michigan has dropped its litigation against the Big Ten over Harbaugh's three-game suspension, and it will accept the punishment levied against the head coach.

From Michigan:

"This morning, the University, Coach Harbaugh, and the Big Ten resolved their pending litigation. The Conference agreed to close its investigation, and the
University and Coach Harbaugh agreed to accept the three-game suspension. Coach Harbaugh, with the University's support, decided to accept this sanction to
return the focus to our student-athletes and their performance on the field.
</item 58>

<item 59>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
— Ryan Selkis 🪳 (@twobitidiot) October 2, 2023

Shameful that Michael Lewis is defending SBF. “They had a great real business. If no one had cast aspersions on the business, if there hadn’t been a run on
customers deposits, they’d still be making tons of money” – Michael Lewis That's not true. They are not a bank, they're… pic.twitter.com/vRKBbgzITe — Dan Held
(@danheld) October 2, 2023

But even so, Noff is defensive: She also believes crypto is no worse than the stock market, which can also be manipulated and mishandled.

“Even when you identify corruption, I don’t think that means we don’t believe in the system in question,” she added.

Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode.
</item 59>

<item 60>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Public reprimands/fines are common penalties under B1G sportsmanship policy. — Adam Rittenberg (@ESPNRittenberg) November 9, 2023

Michigan's 10-page letter to Big Ten released

Yahoo Sports' Dan Wetzel posted Michigan's full 10-page letter to the Big Ten on X (formerly Twitter). The letter outlines Michigan's belief that the Big Ten
would be acting too hastily in suspending Harbaugh or levying any punishment toward Michigan before the completion of a full NCAA investigation.

In the letter, Michigan said the university has not had the chance to review all the evidence and respond, which oversteps the due process allowed for Michigan.
It said Pettiti should not have unilateral authority to punish violations without first having a completed investigation and then a response from the Compliance
and Reinstatement Committee, which would recommend penalties for rules violations.
</item 60>

<item 61>
Vermont Sportsbook Promos and Sports Betting Launch News (Sporting News, 2023-09-26T22:53:28+00:00)
ESPN Bet brings a very familiar brand to sports fans, but a relatively new one when it comes to online sports betting. After acquiring the old Barstool
Sportsbook earlier in the year, ESPN Bet Sportsbook launched the rebranded site in 17 different states in Nov. 2023. The site has already begun taking advantage
of various tie-ins with the renowned sports programming network which has helped in the effort to establish the site in the overall marketplace.

In other states, the ESPN Bet welcome offer has included a 100% deposit match bonus worth up to $1,000 (with a 20x wagering requirement). ESPN Bet has also run
a welcome promo that invites new sign-ups to place a wager of any amount and receive $200 in Bonus Bets split into four $50 Bonus Bets.

Again, we'll keep an eye out for any news regarding ESPN Bet Sportsbook VT.
</item 61>

<item 62>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
Referees once again took the headlines on the opening matchday of the 2023/24 Premier League season following an incorrect VAR decision in Manchester United's
fixture against Wolves.

Gary O'Neil's side were denied a late penalty after a foul from Andre Onana on Sasa Kalajdzic. Despite a long VAR check, Wolves were not given the spot-kick in
injury time and lost the match 1-0.

Fans watching the game were in disbelief when the call was made, and similar incidents have happened since, including against United. Bruno Fernandes said he
would wait for an apology — one that never arrived — after Cristian Romero was not punished for handball in the Red Devils' 2-0 loss to Tottenham, and plenty of
onlookers debated the penalty won by Marcus Rashford in United's subsequent comeback win at home to Nottingham Forest.
</item 62>

<item 63>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Sherrone Moore filled in for Jim Harbaugh as Michigan's coach today.



He was emotional after defeating Penn State.



"I want to thank Coach Harbaugh. ... I love the s— out of you man."



🎥: @CFBONFOX pic.twitter.com/NmXZWrGxCM — The Sporting News (@sportingnews) November 11, 2023

Moore, however, will emerge as a leading candidate for some jobs as a result, and that is a huge victory for one of the nation’s top assistants.

Losers

Connor Stalions

Stalions made a name for himself. He will be remembered as the Michigan staffer as the center of this sign-stealing scandal. Stalions resigned on Nov. 3. The
NCAA investigation whether Michigan was involved with in-person scouting, which is prohibited by the NCAA, put Stalions into the college football consciousness.
</item 63>

<item 64>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
1 Ohio State is a huge television draw and Petitti has a background in TV with the MLB Network. Petitti went heavy-handed instead, maybe a little too heavy
considering the pending legal response from Michigan.

This no doubt is risky on several fronts. The Big Ten made it clear that they still have not linked Harbaugh to any wrongdoing and that this an institutional
penalty based on the findings. The NCAA also will continue its investigation into the Wolverines. The timing of Friday's announcement also was poor – less than
24 hours before the game against Penn State. Petitti upheld sportsmanship within the conference, but it could lead to a long-term rift with Michigan.

Regardless, Petitti did the right thing.

DECOURCY: Michigan got off easy with Harbaugh suspension

Ohio State-Michigan TV ratings

With or without Harbaugh, The Game will draw ridiculous television ratings.

According to Sports Media Watch, three college football games have drew a Nielsen rating of 5.0 or better this season.
</item 64>

<item 65>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
She continued: “The university is gaslighting me. Most of the officials I dealt with did NOT follow proper Title IX policy procedure throughout the process and
has consequently made my experience much worse.” S. also posted the cease and desist letter that had been sent to her. She received a response to the post from
a graduate student at Rutgers University School of Social Work who specializes in violence against women and children and founded a Students Against Sexual
Violence club on her campus: “I work for an organization called Know Your IX. We do work around Title IX and I’ve gone through the Title IX process at my school
as well. I’m so sorry you’re dealing with this treatment from your school.” One Twitter post showed a screenshot of a conversation with someone who appeared to
be a friend of S.’s and seemed concerned: “I don’t know if I’m being too blunt but I promise I’m saying this out of love and concern and not meanness.
</item 65>

<item 66>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
Stern then pointed out how the media rights revenue plays a key role in sports as he used the MLS as an example.

He said, “You look at MLS. MLS takes a big deal with Apple, almost all of their games behind the Apple TV’s paywall. That was the money they could get and they
had to deliver for their industry. Their industry is expected to be a growing business and one of the most sporting ways to be a growing business in sports is
to have growing media rights revenue.”

While he explained that it was a similar case with NASCAR, he added one more angle because of which this deal possibly materialized. It is no secret that the
cable universe has been declining. As Stern discussed, every quarter, there is a drop in a couple of percentages of subscribers, which is very concerning.

This is one of the reasons why NASCAR did not want to gamble solely on cable users.
</item 66>

<item 67>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
He said while the program has been disappointed to hear about the allegations, it also feels that the conference skipped due process of a complete investigation
in suspending Harbaugh on Friday.

Manuel described the suspension as "completely unethical" and "an assault on the rights of everyone (especially in the Big Ten) to be judged by a fair and
complete investigation."

"All of the Head Coaches in the Big Ten (some who have been accused of actively participating in the trading of signals of opponents) and my Big Ten AD
colleagues can rejoice today that someone was 'held accountable,' but they should be worried about the new standard of judgment (without complete investigation)
that has been unleashed in this conference," Manuel said.

Statement from Michigan AD Warde Manuel. “I find that completely unethical, insulting to a well-established process within the NCAA, and an assault on the
rights of everyone (especially in the Big Ten) to be judged by a fair and complete investigation.”
</item 67>

<item 68>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
Say what you will about the adults who were involved in the in-person scouting scandal. Staffer Conor Stallions and assistant coach Chris Partridge are gone.
Harbaugh was suspended. He addressed the team Friday, and McCarthy listened closely.

"The one thing he said that stuck out, the whole mantra, 'The Team, The Team, The Team,'" McCarthy said. "He said we are that team."

That is true. This is the most mature player-led Michigan football team on the field since 1997 – when the program beat Ohio State 20-14 in a top-five showdown
and split the national championship with Nebraska.

Since then, the Buckeyes found a way in these high-magnitude games, with 2006 and 2016 the best examples. On a stage that was somewhere in between those
classics, the Wolverines pointed the pressure in the other direction. Marvin Harrison Jr.
</item 68>

<item 69>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
What do the Giants’ and Vikings’ ownerships think?

“The best first year can be that 7-10 season where you show some promise,” a veteran coach with experience on a half-dozen teams said. “The Giants won a bunch
of games early, people were heaping praise on the head coach, people get the expectation of what the quarterback can be. But oftentimes, you know different
internally because you know the house you are living in. You are inside the walls every single day and you know where the roof leaks, where the foundation is
cracked.”

Buffalo managed such a situation well. The Bills surprisingly reached the playoffs in their first season under Sean McDermott, a euphoric moment after a 17-year
playoff drought. They went 6-10 the next year, then began a steady rise behind Josh Allen and a top defense. There isn’t a Josh Allen on the Giants or Vikings.
</item 69>

<item 70>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
But the reality is that I've told those guys just compete against [Williams]. He's gonna make plays, he's a great football player, but be relentless in terms of
your effort, your attitude, how you attack that guy and to come up big with five turnovers is really impressive."

MORE: Watch college football live with Fubo (free trial)

Right from the start, it was cleat Notre Dame was going to make things hard on the reigning Heisman Trophy winner. Just four plays into the game, Williams
over-threw Lake McRee and Watts picked it off, returning it 38 yards to USC's 12 and setting Notre Dame up for a quick three-play scoring drive.

Midway through the third quarter, with Notre Dame leading 10-3, Williams again threw a pick to Watts, this time Watts nearly returned it to the end zone before
he was stopped at the USC 2. Audric Estime finished the job, scoring the first of two touchdowns to give USC the 17-3 lead.
</item 70>

<item 71>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
The Conference has confirmed that it is not aware of any information suggesting Coach Harbaugh's involvement in the allegations. The University continues to
cooperate fully with the NCAA's investigation.

From the Big Ten:

"The Big Ten Conference's commitment to student-athletes, sportsmanship and the commissioner's duty to protect the integrity of competition will never waver.
Today's decision by the University of Michigan to withdraw its legal challenge against the conference's November 10th notice of disciplinary action is
indicative of the high standards and values that the conference and the university seek to uphold, the University of Michigan is a valued member of the Big Ten
Conference and the conference will continue to work cooperatively with the university and the NCAA during this process."

Monday, Nov. 13

Harbaugh says he'll state his case at Friday hearing

Despite the suspension, Jim Harbaugh held his usual weekly news conference Monday, though he mostly avoided addressing the only topic on anyone's mind.
</item 71>

<item 72>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
$28 billion. And just like that, their target will be met.

USA Today via Reuters NFL, American Football – Taylor Swift reacts while sitting next to Donna Kelce watching the Kansas City Chiefs vs Chicago Bears game
during the first half at GEHA Field at Arrowhead Stadium, Kansas City, Missouri, USA | Image Credits: Denny Medley-USA TODAY Sports/Reuters

And while analysts like Stephen A. Smith may go around telling people they should be embarrassed of themselves for getting so invested in someone else’s
relationship, it is good business for the NFL. TMZ reported that #87’s jersey sales skyrocketed 400% and his Instagram followers by 276%. Yahoo Finance reported
a 53% rise in viewership among teen girls. Who would have thought in their wildest dreams that the NFL would manage to rope in this part of the population? The
October 1 matchup between the Chiefs and the Jets drew 27 million viewers.
</item 72>

<item 73>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Let’s say you’re keeping an eye on the New York Jets vs. the Buffalo Bills, and you see the total shift due to an incoming winter storm. While many bettors will
scramble to get their bet in on the ‘under’ before the lines move too much, it’s a good idea to scope out the prop bets for individual players. The main lines
are shifting, but most of the best sports betting sites don’t have the personnel to keep tabs on every possible player, so you could find value in an ‘under’ on
a quarterback’s passing yards because the lines haven’t caught up yet. There’s greater variety: The three main bet types—moneylines, point spreads, and
totals—are constant in every major sport, but they don’t offer a lot in the way of variety. Prop bets do. They can add interest to a game that may seem
one-sided in the major markets. Larger sporting events, especially the Super Bowl, offer a massive variety of bets, ranging from the typical to the exotic and
everything in between.
</item 73>

<item 74>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
“Of course, I’m disappointed to hear things being said in the press. I want to make sure I maintain my own professionalism in everything I do.”

Advertisement

U.S Soccer’s annual financial reports reveal the salaries of their head coaches and other executives. While Berhalter received a new contract this year, his
previous deal that ran from April 2021 to March 2022, earned him $1.6 million, including $300,000 in bonuses. During that same time, Andonovski earned $446,495,
of which only $50,000 was bonus money. With Hayes expected to earn close to $2 million per year in her deal, this will likely create a knock-on effect for other
international women’s coaches negotiating their next contracts.

U.S. Soccer’s rollout of their new head coach has not been an easy one for the federation’s communications staff, considering that Hayes is essentially
unavailable for any formal ceremonies or media appearances until her time with Chelsea is complete.
</item 74>

<item 75>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
That ruling showed Petitti is not afraid to take on one of the Big Two within the conference. In a letter to Michigan, Petitti tried to dispel those notions.
Via The Athletic's Nicole Auerbach:

“The Conference does not play favorites among its members, nor does it take actions towards its members based on prejudgment or bias. Failing to act under the
extraordinary circumstances here could lead other Conference members to reasonably conclude that the conference has chosen to favor the University over all
other members.”

Tony Petitti, in letter to Michigan, says that the school initially refused to consent to the Big Ten obtaining the spreadsheet and other documents from the
NCAA related to its investigation.



Also makes point to say he's not playing favorites. pic.twitter.com/OgTvTNY1QI — Nicole Auerbach (@NicoleAuerbach) November 10, 2023

Most speculation pinned a potential Harbaugh suspension at two games knowing that the regular-season finale against No.
</item 75>

<item 76>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
The only difference was that Janes did not name the player.

The reporting of Arcia's comments proved to be divisive across the baseball community. Among the most prominent to call out Mintz was Rizzo. The "High Heat"
co-host said she was irritated by "bloggers or podcasters" going into the clubhouse and "ruining it for the rest of us" when "some jackoff comes in at the end
of the season that gets a credential, God only knows why." She called the clubhouse "a sacred place" and defended the players who were upset by the reporting of
Arcia's comments, before she called Mintz out by name.

MORE: Every time Nick Castellanos has interrupted a somber moment with a home run

"First of all, this guy, Jake Mintz, that's not even a reporter," Rizzo said. "That's taking away from true reporters and true journalists.
</item 76>

<item 77>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Here is Michigan’s 10-page letter to the Big Ten responding to the sportsmanship investigation, reporting with @RossDellenger 1/3 pic.twitter.com/P0oYgIbS67 —
Dan Wetzel (@DanWetzel) November 9, 2023

No timetable for Big Ten decision

The Big Ten is reviewing the "lengthy" official response from Michigan and Jim Harbaugh and it's unclear when a potential ruling might come down, says ESPN's
Pete Thamel. His colleague Adam Rittenberg reported Wednesday that a decision was expected by Thursday.

Source: The Big Ten is reviewing the lengthy written responses from both Michigan and Jim Harbaugh. There’s no indication of any timetable on a decision on
potential Big Ten discipline in the case of Michigan’s alleged illegal signal stealing.
</item 77>

<item 78>
NASCAR Might Have Just Saved Themselves With the $7.7 Billion Media Rights Deal (Essentially Sports, 2023-12-01T20:55:57+00:00)
He said, “NASCAR is in a tough situation because they had to deliver more money as well and clearly if they went this route, that’s a good indication that’s
because they had to go this route to deliver more money for the industry.”

While NASCAR secured an impressive deal, there could be downsides to it and Stern explained it beautifully.

Adam Stern points out a key potential drawback with NASCAR’s new media rights deal

Safe to say, NASCAR has been struggling to keep their teams happy in terms of profitability. Since the introduction of the Next Gen cars, it has only become
more difficult for the Cup Series teams and teams in other competitions. While they have taken a commercial hit, they have piled up pressure on NASCAR to help
out in this case.

ADVERTISEMENT Article continues below this ad

In addition to that, Sports Business Journalist Adam Stern detailed one important issue with the new media rights deal. Speaking on the same podcast, he said,
“When you look at the deal with Warner Bros.
</item 78>

<item 79>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
ANN ARBOR, Mich. – Michigan quarterback J.J. McCarthy heard Zak Zinter scream. McCarthy saw tackle Karsen Barnhart holding Zinter's foot in the air. This was a
gruesome scene at Michigan Stadium on Saturday.

No. 3 Michigan lost their senior All-American guard to a broken tibia and fibula with 2:19 left in the third quarter of a tie game with No. 2 Ohio State. Zinter
was carted off in what could have been a turning point in the other direction given his value on the interior line.

"It was a sight that I wouldn't wish upon anyone to see," McCarthy said. "At that moment, seeing the look in everyone's eyes, seeing them rally together, it was
spiritual, honestly. It was a different drive that hit on everybody."

On the next play, senior running back Blake Corum finally broke through the second level of the Buckeyes' defense for a 22-yard go-ahead touchdown.
</item 79>

<item 80>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
On the other, he could emerge as a martyr for Michigan fans given there is reportedly no proof yet he knew of Stalion's rule-breaking.

Harbaugh will have a temporary restraining order hearing on Nov. 17, according to ESPN.com. That will determine whether he returns to the field for the final
two games against Maryland and No. 1 Ohio State.

It's an inescapable fact that Harbaugh is 31-3 – and Michigan is 35-3 – since the program bottomed out at the end of the 2020 season. While it is almost
impossible to quantify how much the alleged in-person scouting and sign-stealing would have helped the Wolverines over the past two seasons, it will be a tough
stain to erase knowing those violations are now on the Big Ten record.

What will Harbaugh do now? That is almost impossible to predict given his combative personality. Would he sign a contract extension and continue to fight the
NCAA? Will Harbaugh finally take the parachute to the NFL?
</item 80>

<item 81>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
"For the big boys, for Blake, for myself, that's music to our ears that he has the confidence in us to go get the extra yard or two yards. That's who we are."

Michigan played to win the game. Ohio State, not so much. The Buckeyes settled for a 52-yard field goal late in the first half, which Jayden Fielding missed
wide left.

Even when Ohio State tied the score at 17-17 with 6:08 left in the third quarter on an up-tempo drive that featured eight straight run plays and a TreVeyon
Henderson touchdown, Michigan answered. The Wolverines scored on every drive in the second half – three field goals and a touchdown.

"It goes back to how they prepare, how they attack things and how they work," Moore said. "I would be doing them a disservice if I went out there and was
conservative."

Say what you will about the adults who were involved in the in-person scouting scandal.
</item 81>

<item 82>
NFL roundup: Pats hit new low as Lions reach 9-3 for first time since 1962 (The Guardian, 2023-12-03T22:11:26+00:00)
The 49ers spent an offseason chirping at the Birds – Samuel called one Eagles cornerback “trash” – and then entered the Linc as a rare betting favorite against
a 10-win team at home.

The Eagles (10-2) suffered a scare when Hurts jogged off the field in the fourth and went straight to the locker room. He was cleared to play and returned to
action with about 10 minutes left. It was not immediately clear when Hurts was injured.

By the time last season’s NFL MVP runner-up returned, the Eagles trailed 35-13 and were on their way toward their first home loss of the season. Hurts did hit
DeVonta Smith for a two-yard TD on his return drive. He finished 26-of-45 passing for 298 yards. Purdy put the finishing touches on the win with a 46-yard TD to
Samuel.

Perhaps all that braggadocio paid off for the 49ers.
</item 82>

<item 83>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
Two years later, Obama signed the Campus Sexual Violence Elimination Act, which strengthened civil rights under Title IX, the federal law enacted in 1972 to
prohibit gender-based discrimination in educational institutions and programs. This move required institutions to use more stringent methods to investigate and
make judgments and offered more guidelines for believing and supporting those who make allegations of rape, assault, or sexual harassment. Under the Trump
administration, some of these policies were rolled back and changed, allowing accused individuals to receive more due process protections. Many universities
have historically mishandled student allegations of rape and sexual misconduct on campus, and Title IX laws became a crucial tool in curbing discrimination and
harassment against students and employees based on sex. But there have also been cases in which the federal law has been manipulated and weaponized against
those on campuses who are from marginalized and vulnerable groups, including faculty. The saga of S. is far from an anomaly. Professor and journalist Sarah
Viren detailed the false sexual harassment accusations against herself and her wife filed with the Title IX Office at Arizona State University.
</item 83>

<item 84>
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
</item 84>

<item 85>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 85>

<item 86>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
The Seminoles were the ones left feeling cheated.

And with that one decision, the committee didn’t just choose teams in a given year. It revealed to the world the ugly truth about college football — this sport
is a beauty contest where decisions on which teams can win the national title are sometimes made as much in a cozy hotel boardroom in Grapevine, Texas, as they
are on the actual field.

The Playoff field is as follows: 1. Michigan, 2. Washington, 3. Texas, 4. Alabama.

Michigan and Washington made it through the season unscathed. Texas lost a nail-biter in its rivalry game to Oklahoma, and the Longhorns, wait for it, beat
Alabama.

We wouldn’t be having this discussion if Florida State’s star quarterback, Jordan Travis, didn’t break his leg two weeks ago. But the Seminoles team that just
beat Louisville 16-6 in the ACC Championship Game was relying on a third-string quarterback. The win was far from impressive.
</item 86>

<item 87>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
The police report also referred to the student by name. Here, we’ll just refer to her as S. Umamaheswar remembered S., the mild and unobtrusive student, a young
white woman, from one of her classes. When a police investigator contacted Umamaheswar, she told them about the mysterious Rate My Professors posts. It turned
out S. had also emailed accusations about Umamaheswar to Southern Connecticut State school officials. As far as she knew, the complaint had gone up to the
president of the school and to the Title IX office, which handles discrimination and harassment complaints, including sexual harassment and misconduct. In one
message to administration on February 9th, 2020, S. wrote: “I genuinely believe Dr. Umamaheswar is a danger to other students as she was to me.” The letter
continued: “She is a pathological liar and capable of twisting words to get what she wants.” The accusations, like the Rate My Professors posts, were baseless.
</item 87>

<item 88>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Michigan took control with the running game. Donovan Edwards ripped off a 22-yard run, and Corum added a 44-yard run to set up a 3-yard TD run. Edwards added a
22-yard TD run on the next drive. The same “Lightning and Lightning” tandem that burned the Nittany Lions last year staked Michigan to a 14-9 halftime lead.

MORE: Michigan got off easy with Harbaugh suspension

Then, the Wolverines took the ball out of quarterback J.J. McCarthy's hand. The Wolverines had 30 rushing attempts and zero passing attempts save a pass to
tight end Colston Loveland that drew a pass interference call. McCarthy finished 7 of 8 passing for 60 yards in what has to be the most conservative
play-calling victory in a top-10 showdown in recent memory. Was this old-school Big Ten football or Big Ten West football in disguise?
</item 88>

<item 89>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
That set the Wolverines up at the 7-yard line. Corum slammed into the line of scrimmage three times before a fourth-and-1.

Corum heard Moore scream, "Smash." Tight end A.J. Barner did his best Triple H impersonation in the huddle: "It's time to play the game."

Michigan goes for it on 4th and goal and Blake Corum punches it in for The Game's first touchdown.



That's Corum's 21st touchdown run of the season 😲pic.twitter.com/TrF5pIpni3 — 247Sports (@247Sports) November 25, 2023

"I gotta score," Corum said. "Run through the hole and I'm about to run somebody over. That makes the hairs on my arm stick up."

Corum scored on a one-yard touchdown for a 7-0 lead. Michigan never played from behind against the Buckeyes. What was Moore thinking in that situation?
</item 89>

<item 90>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Jets would have taken possession with barely more than a minute remaining, no timeouts and Zach Wilson behind center facing a ferocious Eagles pass rush.
Was having Hurts pass in a situation when gaining a first down is unlikely the smart play under the circumstances?

“Are coaches not willing to go against the slight statistical benefit that WPA (win probability added) provides?” the exec asked. “Is it no longer OK to let
your defense win the game when it clearly has a huge talent/performance advantage? This Eagles game was 14-12, not 37-35.”

Critics attuned to the trend toward aggressiveness pounce when teams pass up chances to go for the kill. Coaches know team owners tend to be fans, not football
strategists. They know owners listen to these criticisms. That can provide an incentive to make the aggressive play, to go down swinging.

“Everybody thinks they are playing Brady, Manning or Rodgers in two-minute,” a veteran coach said.
</item 90>

<item 91>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
“They’re reading the tea leaves and wondering why the Big Ten hasn’t done anything yet. Every week and every day that goes by, people are like, ‘Something’s
gotta give.’ It’s getting a little bit out of hand when you see him (allegedly) on the Central Michigan sideline. The playing field is not level right now. How
can you have a team that you know has a competitive advantage over you still being allowed to play? That’s what the coaches are grappling with.”

Advertisement

“It feels like (former commissioner) Kevin (Warren) taking over and then COVID,” the source continued. “Tony’s walking into this situation, and people are
calling for the league to make a statement before they have all the facts.”

Despite frustration from all corners of the conference, sources at four different Big Ten schools said they do not expect the conference to levy any sort of
punishment against Michigan before the season ends.
</item 91>

<item 92>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
This began the race to confirm Hayes had been selected as the USWNT head coach.

Talks between U.S. Soccer and Hayes’ representatives continued even after Chelsea’s press release. The federation’s board convened late on Saturday, Nov. 4 to
approve the selection, even without the final details of the contract settled or signed.

At the end of it all, the sides have agreed to a deal that will make Hayes the highest-paid women’s football coach in the world — though her salary is not tied
to equal compensation with Berhalter. While her salary is in the same range as the USMNT head coach, it’s thought to be a reflection of the market value for
Hayes. With reports that Chelsea was prepared to quadruple her salary to keep her, Hayes herself danced around the details in her first media availability with
the club.

“I believe in private conversations,” she said. “Of course, I’m disappointed to hear things being said in the press.
</item 92>

<item 93>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
He initially told reporters he would speak during a scheduled hearing Friday, but then backtracked a bit and sounded as if he wasn't committed to that course,
pending legal advice.

Harbaugh said he will speak at the hearing on Friday. He said he’s looking for “due process.” Mentioned a civics class he took 40 years ago. “You’re innocent
until proven guilty. I’d like that opportunity.” — Nicole Auerbach (@NicoleAuerbach) November 13, 2023

Harbaugh clarifies that he’s not sure whether he’ll testify Friday. “That’s not my dance floor,” he says. “I’ve watched a lot of shows. I’ve watched Judge Judy
a lot.” — Austin Meek (@byAustinMeek) November 13, 2023

Sunday, Nov.
</item 93>

<item 94>
Line Shopping in Sports Betting - How to Find the Best Odds (Sporting News, 2023-11-06T22:21:05+00:00)
Sportsbooks will move the line or change the odds if the public bets heavily on one side.

Every sportsbook’s goal is to even out the betting on both sides of every bet. That allows sportsbooks to earn the profit built into the odds and lines without
worrying about which side wins.

The betting is rarely the same at every sportsbook. While one sportsbook may be forced to move a line or change the odds because of betting, another won’t.
That’s when you’ll spot a difference between sportsbooks. This difference may allow you to book a bet at improved odds or a more favorable line.

The lines and odds may even be different right from the jump. Either way, the differences are why line shopping always makes sense. Shop around, and you can
find opportunities to lay less, win more, and improve your chances.
</item 94>

<item 95>
Moneyline Betting - What is the Moneyline and How Does it Work? (Sporting News, 2023-11-01T21:25:48+00:00)
New Information: Changes in factors like player injuries, player substitutions, or even changes in weather conditions can affect the perceived outcome of an
event. When such information becomes public, sportsbooks may adjust the odds accordingly.

Changes in factors like player injuries, player substitutions, or even changes in weather conditions can affect the perceived outcome of an event. When such
information becomes public, sportsbooks may adjust the odds accordingly. Professional Bettors: Large wagers from sharp bettors or professional gamblers can
cause the lines to shift. These individuals often have insights or information that can influence the odds.

Large wagers from sharp bettors or professional gamblers can cause the lines to shift. These individuals often have insights or information that can influence
the odds. Initial Miscalculation: Sometimes, the initial odds set by oddsmakers may be perceived as offering value to bettors. In such cases, heavy betting on
one side might indicate that the initial odds were potentially "off," prompting an adjustment.
</item 95>

<item 96>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
Andy Madley awarded Palace a penalty following a check on the VAR monitor.

The decision, which went against Digne, was the wrong call.

Everton 0-1 Manchester City: February 26, 2022

Man City were given a helping hand in their title race against Liverpool after Everton were denied a penalty in the second half.

Rodri misjudged the flight of the ball and it ricocheted off his arm. VAR official Chris Kavanagh stuck with the on-field decision, which later forced referees
chief Mike Riley to apologise to Everton.
</item 96>

<item 97>
Line Shopping in Sports Betting - How to Find the Best Odds (Sporting News, 2023-11-06T22:21:05+00:00)
However, you’d have a winner at the fourth. If you didn’t shop around, you’d never have found that half-point victory and be stuck with a push instead of a
profit.

What is the Vegas line?

Las Vegas sportsbooks set the standard for lines and odds across the country. If a sportsbook is copying a line, it’s usually copying the Vegas line. Most
online betting sites don’t stray too far from the Vegas line, using it as a foundation for setting all lines in every major sport.

If those lines do shift, it’s usually because of increased betting on one side of a bet. Shop lines locally, and you can take advantage when sportsbooks stray
from the Vegas line.

Why do the lines move?

It’s worth reiterating that sportsbooks want an equal amount of money bet on each side of every bet. When that happens, they earn the small profit built into
the odds without concern about who wins or loses.
</item 97>

<item 98>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
When the Phillies beat the Braves in Game 4 to eliminate Atlanta and advance to the NLCS, players in the Philadelphia clubhouse celebrated by repeating, "Atta
boy Harper."

While the comments became a spark for the Phillies, it also became a subject of controversy. Players, including the Blue Jays' Kevin Gausman, decried the
situation as a mistake by Mintz to report the comments, which were said out loud in the locker room rather than said in an interview setting. Others defended
the situation, saying that anything in the clubhouse is open to be reported on.

MORE: Why Arcia's comments motivated Harper after NLDS Game 2

But perhaps the biggest backlash came from MLB Network's Alanna Rizzo, who blasted Mintz on "High Heat" for reporting on the incident. Following a BBWAA
statement, Rizzo both publicly and privately apologized to Mintz for her reaction.

Here's what you need to know about the controversy.
</item 98>

<item 99>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea have a THIRD goal disallowed as Sterling is offside 🤯 pic.twitter.com/brMes6qQQ7 — Mail Sport (@MailSport) November 6, 2023

Reece James avoids red card despite elbow to Destiny Udogie

While two Tottenham defenders escaped an early shower earlier in the match for incidents that could have potentially seen them off, Chelsea also had a player
avoid further punishment just before halftime.

Reece James caught Destiny Udogie in the face with a trailing elbow while challenging for a bouncing ball in the air. Referees have been strict with incidents
such as these, and it was surprising to see James get away with just a yellow card.

The incident was indeed reviewed, but the VAR official did not ultimately advise a check for Michael Oliver.
</item 99>

<item 100>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
In a game with names like Caleb Williams, Sam Hartman, Zachariah Branch and Audric Estime, it felt like there might be no more room for anyone else to play the
role of hero.

Enter Xavier Watts. The Notre Dame safety was a wrecking ball against Williams and the USC offense, picking off Williams twice, forcing a fumble and taking
another fumble in for a score. Williams finished the contest with arguably the worst game of his career as No. 21 Notre Dame rode the crucial turnovers and a
relentless pass-rush to an overwhelming 48-20 win at home against No. 10 USC.

"I think the entire team was hungry," Notre Dame coach Marcus Freeman said after the game. "We had a sour taste in our mouth. But the reality is that I've told
those guys just compete against [Williams].
</item 100>

<item 101>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
And there began the story of the rise and decline of one of baseball’s biggest controversies.

The Story Behind the Cheating Scandal That Rocked the 2017 MLB Season

ADVERTISEMENT Article continues below this ad

Jeff Luhnow had always been more about the numbers than people. Wanting to take out the humanity factor from baseball, he was almost an outcast in the sport
when Jim Crane hired him. But his radical approach had worked in St. Louis, giving them two championships in six years. Why not the Bayou City next?

The Houston Astros had not seen a World Series title yet and hadn’t even made the playoffs since 2005. Apparently desperate for any measures, they resorted to
cheating. Perhaps the biggest surprise was that Luhnow didn’t consider his methods to be dishonest.

As it turned out, the Astros had stolen signs throughout the 2017 season and the beginning of 2018.
</item 101>

<item 102>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
USC's defense held Notre Dame to just 251 total yards of offense, 51 fewer than the offensive yards by the Trojans. Notre Dame was only three-for-10 on third
down compared to six-of-13 by USC. But a 5-0 turnover margin will be difficult for any team to overcome, and it frequently helped Notre Dame have only a short
field to work with. The Fighting Irish, on average, started drives at their own 47, while the Trojans began drives on average at their own 28.

Watts made the headline-grabbing plays, but a massive part of the Fighting Irish's defensive success came in the trenches. The defensive line by Notre Dame
tallied six sacks of Williams and three more hits as it frequently pressed the Trojan quarterback. Williams finished the game just 23-for-37 with 199 passing
yards with one passing touchdown and three picks.

The Sporting News tracked updates and highlights from Saturday's Week 7 game between USC and Notre Dame.
</item 102>

<item 103>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
2 now, and the debate with the Buckeyes and No. 1 Georgia is going to perk up more than ever. They are the three best teams in the country, but only one has
uncertainty with the head coach.

Whether they admit it or not, Michigan still needs Harbaugh for those moments, especially in two weeks.

The reality is he might not be present for that one either.
</item 103>

<item 104>
Taylor Swift-Travis Kelce timeline: Everything to know about rumored romance between pop star, Chiefs TE (CBSSports.com, 2023-10-12T23:21:52+00:00)
Some found issue with these changes, but the NFL said this is a "pop cultural moment" and they are acting as such.

"We frequently change our bios and profile imagery based on what's happening in and around our games, as well as culturally," the NFL wrote in a statement. "The
Taylor Swift and Travis Kelce news has been a pop cultural moment we've leaned into in real time, as it's an intersection of sport and entertainment, and we've
seen an incredible amount of positivity around the sport."

Oct. 6: Travis and Jason think the NFL is doing too much

The NFL is really digging into the Swift-Kelce coverage, and not everyone is a fan, including the people involved.

"I think it's fun when they show who's at the game," Travis said. "I think it brings a little bit more to the atmosphere, brings a little bit more to what
you're watching. But at the same time, they're overdoing it a little bit."
</item 104>

<item 105>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
The specifics of how that will work without Hayes’ involvement remain a mystery. It would be understandable for players to feel like they are still auditioning
for an absent director until May rolls around, while still knowing they must perform at the USWNT standard.

Along these same lines, there is at least the suggestion that the federation could be willing to sacrifice coherent preparation for this upcoming Olympic
tournament to focus more on the longer-term project of the 2027 World Cup. That itself represents a marked change from the expectations and pressure of constant
performance and winning that the team is known for.

Is that a good or a bad thing? Perhaps a little bit of both. The USWNT shouldn’t be ruled out of contention for the Olympics by any stretch, but this past
summer’s World Cup did reveal that the problems facing the team are far more foundational than just poor coaching decisions or the strange midfield chemistry.
Balancing realism with the pressure to win feels like a much more sustainable path forward for the USWNT.
</item 105>

<item 106>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Penn State-Ohio State (5.3), Colorado-Oregon (5.2) and Ohio State-Notre Dame (5.1) make up that list. Michigan-Penn State should join that list on Saturday, but
the intrigue around The Game this year could double all of those games.

Last year's matchup drew an 8.05 with 17.1 million viewers. Michigan won the last two meetings and has a chance to win three in a row in the rivalry for the
first time since 1995-97. Ohio State is No. 1 in the College Football Playoff rankings. Harbaugh (2-5) and Day (1-2) both have losing records in this rivalry
matchup, and the Big Ten East, CFP and perhaps national championship are on the line.

Will this game draw a 10 Nielsen rating and 20 million viewers? It's not out of the question, and there will be enough WWE-like promos leading up to this game
to get both fan-bases frothing.
</item 106>

<item 107>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Was this old-school Big Ten football or Big Ten West football in disguise?

Michigan's defense clamped on Penn State quarterback Drew Allar (10 of 22, 70 yards, TD), and the Nittany Lions had one play of more than 20 yards. Corum closed
the drama with a 30-yard TD.

The same-old questions about Nittany Lions coach James Franklin in big games resurfaced, but those are back-page headlines in the Big Ten East race. The quirky
tiebreaker involving Big Ten West opponents? That's out the door. The winner-take-all showdown between Ohio State and Michigan? There are a full two weeks of
anticipation for that now.

Harbaugh reportedly watched the game from the team hotel, and now the leading piece of drama returns. Moore's postgame emotion was a headline, but there is a
reality that set in through a brutal watch of a second half.

McCarthy is a leader.
</item 107>

<item 108>
Michigan State hires Jonathan Smith: Oregon State coach leaves alma mater to take over Spartans job (CBSSports.com, 2023-11-25T23:12:10+00:00)
Tucker was promptly suspended before the school fired him with cause several weeks later. The Spartans went on to finish 4-8 with assistant Harlon Barnett
serving as interim coach the rest of the way, ending the season with a 42-0 loss to Penn State on Friday.

While Michigan State has found itself playing in a stacked Big Ten East division for roughly the last decade -- Michigan, Ohio State and Penn State have all
been annual opponents -- that will change in Smith's debut season as the Big Ten expands and does away with divisions. Smith will also get the chance to face
some familiar opponents from his time at Oregon State given that four Pac-12 schools are joining the conference. As far as the 2024 season is concerned on that
front, Michigan State still faces Ohio State and Michigan (the Wolverines are a protected rival) but avoids Penn State. Oregon is the only newcomer it will face
next fall, with the Spartans set to travel to Eugene, Oregon, in early October.
</item 108>

<item 109>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
I got caught up in the heat of the moment."

"What I said was completely off base and I've had an interesting 24 hours and I've learned a lot more and I apologize to Jake. I talked to him already, I
apologized to him privately and I also apologize to him publicly," Rizzo said. "They do a good job in the clubhouse and I was completely inaccurate in my
assessment of what went down there."

Alanna Rizzo gave "a very heartfelt apology to Jake Mintz and the entire BBWAA" pic.twitter.com/rT9tjSWLY3 — Awful Announcing (@awfulannouncing) October 13,
2023

Mintz, though calling her initial comments "incredibly hurtful/uncalled for," wrote on X saying that he was "glad she apologized," and asked people not to toss
hate to her.
</item 109>

<item 110>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
McCarthy is a leader. Corum (26–145, 2 TDs) and Edwards (10-52, TD) can grind on anybody. The defense now has allowed just 7.5 points per game.

But the Wolverines will not be able to beat Ohio State the same way they beat Penn State. That 20-yard box will stretch across the entire country, and it
requires a coach ready to make those legacy-defining decisions. The Buckeyes have Heisman Trophy candidate Marvin Harrison Jr., and he was the separator when
Ohio State beat Penn State 20-12 on Oct. 21. The Buckeyes have a top-five defense, too, and all of the back-and-forth rage between those rivals will reach a
1970s pitch – 1973 for those who know – as they barrel toward another 11-0 vs. 11-0 showdown at the Big House.

Who is the good guy? Who is the villain?
</item 110>

<item 111>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
Michigan never played from behind against the Buckeyes. What was Moore thinking in that situation?

"Let's go," Moore said. "That's it. The players just practiced so well this week, and when you have confidence they are going to execute at a high level, it's
just like first down."

Moore favored a conservative game plan the previous two weeks against No. 11 Penn State and Maryland; one that amounted to 91 running plays and 31 pass
attempts. Yet he was the aggressor in The Game. The Wolverines converted three fourth-down conversions in the first half. McCarthy – who finished 16 of 20 for
148 yards and a TD – threw a 22-yard touchdown to Roman Wilson between two defenders for a 14-3 lead.

Interim coach Sherrone Moore leads Michigan to win

​​"Coach Moore said from the get-go that he was going to the most-aggressive game he's ever called," McCarthy said.
</item 111>

<item 112>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
In conversation with his brother Jason, 35, the two addressed concerns from longtime football enthusiasts who were frustrated by the constant Swift references
throughout Sunday’s game at MetLife Stadium.

Not only did the football league promote last Sunday’s game by speculating whether the Grammy winner will attend the Chiefs-Jets match, but cameras were
constantly panning to the star-studded suite. During the game, Swift was joined an A-list group of guests, including her best friends Blake Lively and Ryan
Reynolds, Game of Thrones star Sophie Turner, and actor Hugh Jackman.

The NFL also introduced a special segment with Carson Daly and The Voice, where the famed host attempted to explain the specifics of football to “Swifties.”

In the New Heights podcase episode, titled “The NFL Needs to Calm Down”, Jason asked his brother plainly whether he thought the football was “overdoing it” with
the coverage of Swift during the game.

“I think everybody is just, like, overwhelmed,” the Chiefs tight end replied.
</item 112>

<item 113>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The 2017 Eagles won a Super Bowl with rookie Jake Elliott performing well. The 2012 Super Bowl champion Ravens had rookie Justin Tucker, while the 2006 Patriots
trusted rookie Stephen Gostkowski.

4. Do they make wristbands for head coaches? That is not the only question facing the Broncos.

Denver Broncos coach Sean Payton has made clear his frustration with quarterback Russell Wilson in myriad ways, including when he suggested Wilson could at some
point wear a wristband if it would help speed up communication in the huddle.

We joked on the Football GM Podcast that the head coach himself could have used a wristband to assist with game management after the Broncos called timeout
before punting with 22 seconds left in the first half of a 19-8 defeat at Kansas City in Week 6. Payton said he thought Denver was heading into third down, not
fourth, when he called timeout, helping the Chiefs’ drive to a field goal.

It wasn’t an isolated miscue.
</item 113>

<item 114>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
He has denied knowledge of the alleged scouting.

GO DEEPER Ten thoughts on the Big Ten's 2024 schedule

Required reading

(Photo: David Berding / Getty Images)
</item 114>

<item 115>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
They have, and the last two years ended with victories in the Big Ten championship game before losses to Georgia and TCU in the CFP semifinals. The NCAA
investigation will continue, but if Saturday proved anything, the Wolverines will play out the rest of the season on their terms.

This Michigan story is far from over, and Harbaugh returns Monday.

Boom, indeed.
</item 115>

<item 116>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
… No doubt this all has had a profound effect.

“This guy’s being investigated for three different things now between the (alleged) illegal signal stealing, the (alleged) illegal recruiting during COVID and
that investigation into the offensive coordinator and alleged computer hacking. There are guys (on that call) who could lose jobs, and then there’s this guy
over here (Harbaugh) who is gonna get a new, bigger contract now, and they won’t do anything about him.”

Asked to describe the tone of the coaches’ sentiment expressed to Petitti, another Big Ten coach called it “angry” — particularly at the Big Ten’s lack of
action, or even apparent interest in taking any.

“Everybody’s upset,” that coach told The Athletic. “Why is nothing being done? We want to know, what else do you need to know to take action? We (the Big Ten
head coaches) want something done now.
</item 116>

<item 117>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea were given a penalty and Tottenham went down to 10 men. #TOTCHE pic.twitter.com/sOzTrxgBzm — NBC Sports Soccer (@NBCSportsSoccer) November 6, 2023

Watch in UK:

"AMID FRENZY AND FURY!" 🤯



Cole Palmer levels for Chelsea as Cristian Romero sees red! 🟥 pic.twitter.com/1oULwk1uOP — Sky Sports Premier League (@SkySportsPL) November 6, 2023

Nicolas Jackson goal disallowed for offside

Chelsea would see a third goal of the half disallowed as Nicolas Jackson put the ball in the net on 37 minutes but Raheem Sterling was offside in the buildup
just past the midfield stripe. There's very little argument to be had here, and the game played on.

While it was a decision that featured little, if any, controversy, it added to the mayhem of the half and contributed to the game's overall narrative.
</item 117>

<item 118>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In a blog post ahead of today’s hearing — which deploys a crisis-PR-esque headline claim of “setting the record straight” — she criticized the article as “a
series of insinuations looking for a home”; claiming it paired an outline of “a selection of meetings I had, of events I attended, or conferences I addressed”
with “a conspiratorial tone” in an attempt “to create the impression of financial influence where there is none”.

Fotiadis was asked by the LIBE committee about the accusation that the journalists had, essentially, been spreading disinformation — and specifically whether he
believed Johansson and the Commission’s response to it amounted to a restriction on media freedom. He responded by saying he did not think that was the case.
But went on to express surprise at how the Commission had reacted to the scrutiny — to its instinct to deploy “spin-doctor” tactics to try to discredit the
article, rather than engaging with the substance of the concerns being raised.
</item 118>

<item 119>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
The Sporting News breaks down each memorable moment in what was an action-packed opening 45 minutes.

MORE: Recap the Premier League match with commentary, highlights, & more from Tottenham vs Chelsea

First half of Chelsea vs Tottenham features multiple VAR reviews

The game got off to a flying start as Dejan Kulusevski opened the scoring for Spurs, benefitting from a large deflection off Chelsea defender Levi Colwill which
left Roberto Sanchez with no chance to make a save.

With both sides flying forward with electric attacking intent, the match got out of hand quickly.

Heung-Min Son goal disallowed for offside

The flood of VAR interventions came on a relatively innocuous decision where Heung-Min Son seemingly put Tottenham 2-0 up in the 14th minute, but on review the
play appeared extremely tight. Ultimately, Son did look as if he was just an inch offside, and the goal was ruled out.

📸 - The official VAR image, offside! No 2-0!
</item 119>

<item 120>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Randy Mueller raised the thought last week, recalling examples from his career as a GM when offering a pick one round higher than a prospect’s actual draft
round proved alluring. Detroit used a third-round choice for Hooker, who is recovering from ACL surgery. Hooker would have been valued higher if healthy. Could
that be true again at some point in the future?

• News that Indianapolis Colts rookie quarterback Anthony Richardson might undergo season-ending shoulder surgery could carry a silver lining. Richardson got to
play enough for the Colts to evaluate where he stands, but if he shuts it down for the season, neither he nor the team would have to suffer through a full
season of growing pains. Gardner Minshew’s three-pick game against Jacksonville on Sunday works against the idea Indy is better positioned to compete with the
journeyman in the lineup, but most coaches and execs I’ve spoken with believe that to be the case in the short term.
</item 120>

<item 121>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
Cameras in a ballpark are ideally for challenging calls, but what was one more purpose? The funny thing is, teams have tried to catch on to their rival team’s
signs since competitive baseball became a thing. The communication between the catcher and the pitcher can be key to hitting. But the 21st century has an added
advantage – technology.

Behind the scenes, players could see a live feed from the camera. Then-bench coach Alex Cora decided to get a screen installed in the dugout. Players or
managers would watch the live feed on the television placed in the tunnel leading from the dugout to the clubhouse. The irony lay in the method they used to
then really the information to whoever was up to bat on the plate.

Having tried out different methods of shouting and calling, the Astros landed on, of all things, a trash can. Players would bang on them, often using bats, with
different rhythms signifying different pitches.
</item 121>

<item 122>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 122>

<item 123>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
That figure was 7.8 in Mahomes’ first year as the starter and has climbed every season since. It’s a testament to the Chiefs’ adaptability, but also a
reflection of plummeting explosive play rates.

Exec comment: “Yeah, it looks harder for them on offense until Mahomes finds (Travis) Kelce on every major third down, every major two-minute play, every major
touchdown. Kansas City has the luxury of their best players being their toughest players. Chris Jones is a very tough player. Kelce is a very tough player.
Mahomes is a very tough player. You wonder why they win the games? Because the games are won by the toughest teams most of the time.”

• Philadelphia Eagles: Has Jalen Hurts regressed? Where are the explosive pass plays?

What I think: Explosive passing is down through most of the league, including for the Eagles.
</item 123>

<item 124>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:22 p.m.: Williams connects with Mario Williams right at the line of scrimmage to convert the third-and-4 at the USC 45.

8:21 p.m.: Jet sweep by Washington picks up 10 to the USC 35, following by a rush of six by Jones right up the middle. Trojans now have 47 yards on the ground
as they look to wake their offense up in the first half.

8:20 p.m.: USC will start its drive from its own 25.

8:16 p.m. Notre Dame scoring play: On a third-and-7, Hartman throws a short pass out to Mitchell Evans, who is stopped right away only for a gain of five. Notre
Dame is forced to settle for the 36-yard field goal, which Spencer Shrader successfully boots. Notre Dame 10, USC 3

8:14 p.m.
</item 124>

<item 125>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
— Nicole Auerbach (@NicoleAuerbach) November 11, 2023

Harbaugh hearing coming down to wire before Penn State game

ESPN's Pete Thamel reported it's unclear Harbaugh will be granted a hearing in time to be able to coach against Penn State. With kickoff scheduled for noon ET,
Thamel said "the drama's going to go right up 'till noon."

Latest from ⁦@CollegeGameDay⁩ on Jim Harbaugh’s TRO legal filing. Will he coach Michigan at Penn State today? pic.twitter.com/bz3R1eYxI9 — Pete Thamel
(@PeteThamel) November 11, 2023

The case is reportedly in the hands of Judge Carol Kunhke, a Michigan alumnus.

Harbaugh was not on the Michigan team bus with other coaches and players when it arrived at Beaver Stadium Saturday morning.

Michigan players and coaches arrive. No Jim Harbaugh on the bus.
</item 125>

<item 126>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
ESPN reported that Big Ten coaches and athletic directors encouraged Big Ten commissioner Petitti to act last week, but that resulted in action before the NCAA
investigation concluded.

Do you wonder what the SEC and commissioner Greg Sankey privately think about all this? For the Big Ten, it is an ugly run of bad behavior on and off the field
for a conference that is welcoming four new members next season in Oregon, UCLA, USC and Washington.

To be determined

Michigan

Michigan is 10-0 and on track to meet No. 1 Ohio State for another blockbuster matchup in college football’s best rivalry. On the field, the Wolverines remain
on track for a third straight Big Ten championship and shot at the College Football Playoff.

But this is about more than football.

Will more penalties come from the Big Ten and NCAA as a result of the in-person scouting scandal that has not left the college football consciousness this
month? Will the Harbaugh-Petitti battle lead to an unsettling end for Michigan?
</item 126>

<item 127>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
“One year ago, it looked like the defendant was on the top of the world,” began Thane Rehn, a prosecutor for the government, in his opening statement. The
former CEO of FTX oversaw a supposedly thriving crypto exchange, jetted between international locales, and hobnobbed with celebrities like Tom Brady and Larry
David. He repeatedly emphasized to customers that their money was safe and secure.

But “all of that, all of it, was built on lies,” Rehn declared to the jury. “Behind the curtains, he was not what he appeared to be.” What followed was a
roughly 30-minute story that repeatedly emphasized how Bankman-Fried allegedly stole customer funds to facilitate his jet-setting lifestyle, donate millions to
political candidates, and finance risky bets.

The key to his alleged scheme? Alameda Research, a crypto hedge fund he also owned, argued Rehn.
</item 127>

<item 128>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
17

Michigan fires coach connected to destroying evidence in investigation

Yahoo Sports' Ross Dellenger and Dan Wetzel reported on Friday that the NCAA's investigation into the sign-stealing and advanced scouting operation has found
that Stalions was at least partially funded by a Michigan booster, named as "Uncle T," and that linebackers coach Chris Partridge, who was fired by Michigan on
Friday, is alleged to have destroyed evidence on a computer pertaining to the sign-stealing allegations.

The report states Partridge is not believed to have had prior knowledge of the sign-stealing operation, but then later worked to cover it up. In a statement on
his firing, Michigan appeared to indicate a connection between Partridge and the NCAA's investigation, which Dellenger and Wetzel reported is still in the early
stage:

From the outset, our focus has been on seeking due process and allowing the NCAA to conduct a fair and deliberate investigation.
</item 128>

<item 129>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Judicial officer: Timothy P. Connors



Connors is a U-M lecturer, adjunct professor at Wayne State and Vermont. pic.twitter.com/WR4G4WTtfH — Chris Vannini (@ChrisVannini) November 11, 2023

Michigan players respond to Harbaugh suspension

J.J. McCarthy and a handful of other Michigan players tweeted "Bet" at the same time on Friday night, hours after Harbaugh was suspended for the remainder of
the regular season. McCarthy wore a shirt that said "Free Harbaugh" when the 59-year-old was serving a separate suspension at the start of the season.

Michigan players had a simple message on social media following Jim Harbaugh's suspension 👀
</item 129>

<item 130>
VAR apology list in Premier League: Updated list of PGMOL apologies for referee mistakes in English football (Sporting News, 2023-09-30T21:27:02+00:00)
It was one of many decisions the Seagulls were not happy about.

Mitoma penalty... ❓

Dunk penalty... ❓

Mitoma handball... ❓

Mac Allister handball... ❓



Dermot Gallagher dissects Spurs vs Brighton 🔍 pic.twitter.com/hw86oA4frs — Sky Sports Premier League (@SkySportsPL) April 10, 2023

Arsenal 1-1 Brentford: February 11, 2023

Arsenal were denied two points in their race for the title after VAR's Lee Mason did not use the right player when checking for an offside in Brentford's goal.

Mikel Arteta was not happy after the game. He said: "That wasn't a human error. That was a big, big, big not conceiving and understanding your job."

Crystal Palace 1-1 Brighton: February 11, 2023

Incredibly, the referees made another wrong offside decision on the same day.
</item 130>

<item 131>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
The phrase “Take the trash out” took a life of its own.

Facing Cheating Allegations, Tom Brady’s Successor Mockingly Asserts that He’s not a Houston Astros Fan

ADVERTISEMENT Article continues below this ad

But it wasn’t just baseball fans who were furious, other sports also considered it a tragedy. Fair play is taken seriously; no one likes being cheated out of an
award. Even NBA star LeBron James spoke out in criticism against Houston.

Has MLB Taken Any Action to Stop It From Happening Again?

Before the details of the scandal came out, MLB had handed out warnings here and there against sign stealing. After this fiasco, new restrictions in 2020
prevented the video replay from including the catcher’s signs. In 2022, PitchCom devices also debuted. They allow a pitcher to communicate with the catcher
without signs and a few other players on the field can also wear it. But will these tactics help?
</item 131>

<item 132>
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
</item 132>

<item 133>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 133>

<item 134>
Point Spread Betting - What is a Point Spread Bet? (Sporting News, 2023-11-01T22:50:52+00:00)
Do point spread odds change?

Yes, point spread odds can change, and these shifts are commonly referred to as "line movement."

Lines move when the point spread or the odds associated with a particular bet change after sportsbooks have initially set them. There are several reasons for
these adjustments.

One of the most common causes is an imbalance in the amount of money being wagered on one side of the bet. If a significant majority of bettors are placing
their money on one team to cover the spread, the top sports betting apps will adjust the point spread to make the other side more appealing, thereby balancing
the betting action.

Another factor that can affect the spread odds is the occurrence of unexpected events, such as injuries to key players, changes in team strategies, or even
significant weather events that might impact a game's outcome.

For instance, if a star quarterback is announced as injured just days before a big game, the point spread might shift in favor of the opposing team.

Moreover, information and public perception play a role.
</item 134>

<item 135>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
sources indicate a Big Ten response is coming early this afternoon. Michigan leaves at 1 and flies midafternoon out of Detroit after getting through security
checks, per usual routine. — Heather Dinich (@CFBHeather) November 10, 2023

Thursday, Nov. 9

Big Ten considering 'range of possibilities' for Harbaugh

ESPN's Adam Rittenberg reported there are a "range of possibilities" the Big Ten is considering as punishment for Harbaugh. The possibility of a suspension has
often garnered most of the headlines, but Rittenberg reported the conference is also considering a significant fine.

While we wait ... although Big Ten has considered a suspension for Michigan coach Jim Harbaugh, it is considering a range of possibilities, including a
significant fine, sources told @CFBHeather and me. Public reprimands/fines are common penalties under B1G sportsmanship policy.
</item 135>

<item 136>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Yahoo says a multi-game suspension for Harbaugh is on the table, though Michigan is fully expected to fight a ban if one is handed down. It would be Harbaugh's
second suspension of the season, as the Wolverines self-imposed a three-game ban on Harbaugh to start the season amid an NCAA investigation that found Harbaugh
lied to investigators.

Saturday, Nov. 4

Harbaugh 'likely' to be suspended

According to The Athletic's Pete Thamel, the Big Ten might be getting closer to handing down a suspension for Harbaugh.

"Over the past few days, Petitti has spoken with the athletic directors, he's spoken with the presidents, he's spoken with the coaches. And the next steps
appear that there will be some type of punishment for Michigan. The most likely scenario here is some type of suspension for Jim Harbaugh," Thamel said on
ESPN's "College GameDay."
</item 136>

<item 137>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 137>

<item 138>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
I was ready to hear this pursued further — but then it, too, was dropped.

I think the defense was also trying to suggest that the government had coerced Ellison’s testimony, by suggesting that she had pleaded guilty to a charge of
defrauding investors that she couldn’t have been involved in. After all, she didn’t prepare materials for them. Unfortunately, she did say that she had
conversations with investors as part of their due diligence — and, of course, Alameda was taking on losses from FTX to keep FTX’s balance sheet pristine. This
line of questioning felt like a waste of time.

There were rather a lot of sidebars during the cross-examination, to the point that when one occurred, several jurors looked entertained. There were a few
yesterday, too, including one in which the prosecution complained that Bankman-Fried was visibly scoffing at Ellison’s answers, according to the court
transcript.
</item 138>

<item 139>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
Helmet technology

CBSSports.com reported on Oct. 20 that the NCAA rules committee is giving teams the option of coach-to-player helmet communication to relay plays from the
sideline during bowl season this year. Tablets will inevitably follow, and here is the sliver of good that will come from this scandal.

It's about damn time. Death to sandwich-board playcalling, please. Bring on those playsheets where coaches simply have to cover their mouth. This is one
instance where emulating the NFL game is overdue.

Sherrone Moore

If Moore is going to be a head coach, then Saturday’s victory against the Nittany Lions was a fitting audition. The Wolverines rushed for 227 yards – including
32 straight run plays – in grinding out a top-10 victory at one of the toughest environments in the FBS at Beaver Stadium.

Moore was emotional - complete with NSFW language – in the aftermath.

Sherrone Moore filled in for Jim Harbaugh as Michigan's coach today.
</item 139>

<item 140>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
Williams threw another interception on the following drive, the first time he had ever thrown three picks in a single game in his career, and Notre Dame again
cashed in the turnover for seven more points.

Late in the fourth quarter, with USC desperately trying to stay in the game, Watts recovered a fumble after a reception by Mario Williams and raced it into the
end zone. Following that turnover, with his team trailing 48-20, Lincoln Riley pulled the starters. The backup running back fumbled the ball on USC's final
drive, forced by — guess who — Watts, and Notre Dame ran down the clock from there.

"Just thank you to all my teammates," Watts said after the game. "None of that would have happened without them. All the pressure they brought, the good
coverage down the field."

In a season in which so much has been made of USC's defensive woes holding back the offense, it was the other way around on Saturday.
</item 140>

<item 141>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
This sport’s identity crisis has existed since the inception of the College Football Playoff a decade ago, but never before have we had to come to terms with it
the way we did on Sunday.

That identity crisis? Whether the teams that play for the national championship should be the best or the most deserving. In the nine years before this season,
the best and most deserving seamlessly became one, resulting in cut-and-dried decisions on which teams would make the field.

Advertisement

In the final season of the four-team era — before it expands to 12 in 2024 — the CFP committee was charged with a very difficult decision that was guaranteed to
result in a worthy team feeling cheated. The committee, for the first time, was actually going to have to choose what it values more — the teams that earned it
or the teams that look the best on TV.

Florida State, the most deserving, became the first unbeaten Power 5 conference champion left out of the field. The Seminoles were the ones left feeling
cheated.
</item 141>

<item 142>
Michigan sign-stealing scandal winners and losers, from Jim Harbaugh to Tony Petitti (Sporting News, 2023-11-11T22:50:13+00:00)
According to ESPN.com, Stalions allegedly purchased tickets to more than 35 games involving Big Ten and potential CFP opponents.

Photos also surfaced os a person who resembles Stalions on the Central Michigan sideline during the Chippewas' opener against Michigan State on Sept. 1. Central
Michigan has yet to confirm who that person was, another layer to a wild Stalions story that has supplied endless meme and conspiracy material on social media.

Stalions might be the fall guy who saved Michigan from further wrath from the Big Ten and NCAA or the reason the Wolverines' national championship season
unraveled. That fate is yet to be determined, but at minimum he will be one of those controversial names we'll never forget, like Harvey Updyke and Nevin
Shapiro.

Jim Harbaugh

On one hand, Harbaugh could serve his second suspension within one season and further NCAA punishment could be coming down the line.
</item 142>

<item 143>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
“I think everybody is just, like, overwhelmed,” the Chiefs tight end replied.

“Take away your feelings for Taylor,” Jason added. “What is your honest opinion on how the NFL is treating celebrities at the games?”

Seemingly beating around the bush, Kelce remarked: “I think it brings a little more to the atmosphere, it brings a little bit more to what you’re watching. But
at the same time, I think...”

Before his younger brother could continue his thought, the Philadelphia Eagles player chimed in: “They’re overdoing it.”

“They’re overdoing it a little bit, for sure,” Kelce agreed. “Especially my situation. I think they’re just trying to have fun with it.”

While sports lovers may not be too pleased with the NFL’s focus on Swift, the football league’s supposed obsession with ongoing Swift and Kelce dating rumours
has paid off in terms of ratings.
</item 143>

<item 144>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Jim Harbaugh’s attorney, Tom Mars, tells ESPN he fully expects Jim Harbaugh to fly with the team to Penn State. “I’m confident he’s going to be on that plane
one way or another," Mars said. — Pete Thamel (@PeteThamel) November 10, 2023

Punishment options for Michigan

Dinich has reported the punishment could be anything, ranging from "indefinite suspension to public reprimand or lofty fine." However, she also reported that
there is potentially a limit to what the conference can do without permission from an executive board. Anything more than two games or a fine of $10,000 would
require special permission.

Please remember the Big Ten has considered a WIDE range of punishments - everything from indefinite suspension to public reprimand or lofty fine, sources tell
me n @ESPNRittenberg … no assumptions. We have to wait for the news, but a suspension is certainly on the table.
</item 144>

<item 145>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
A decade ago, the Houston Astros were struggling to stay afloat. Parting ways with the National League after 50 years of play, the team was looking forward to
an American League move. Hoping that their fortunes would be reversed from regularly ranking near the bottom of divisional standings, the Stros applied every
method they could think of to win. But they weren’t all above board.

America’s Favorite Video Today

Jim Crane had obtained club ownership on Nov. 17, 2011. That same year, he brought in Jeff Luhnow, former McKinsey & Company management consultant, as General
Manager. In 2014, Crane brought in A.J. Hinch as the manager after the firing of Bo Porter. And there began the story of the rise and decline of one of
baseball’s biggest controversies.
</item 145>

<item 146>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
— Pete Thamel (@PeteThamel) November 9, 2023

Big Ten commissioner to miss College Football Playoff meeting Thursday

Tony Pettiti is set to be absent from the College Football Playoff meeting set to take place in Dallas on Thursday. That leads to further speculation that
punishment could be coming soon in Michigan's sign-stealing scandal.

Big Ten commish Tony Petitti will NOT be in Dallas for today’s @CFBPlayoff meeting. — Heather Dinich (@CFBHeather) November 9, 2023

Wednesday, Nov. 8

Ohio State denies having shared Michigan's play signals with Purdue

Ohio State coach Ryan Day was asked about the allegations that Ohio State had given information about Michigan's signs to Purdue before the Big Ten championship
game in 2022. He denied them forthright.

“I can tell you this right now that nobody here did any of that,” Day said, per the Columbus Dispatch.
</item 146>

<item 147>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
Needless to say, cheating is never taken in a positive light. Players once accused of using PEDs face the consequences long after they have been retired. It’s
only been six years since 2017, and the league is still angry. Back then, social media was a landmine that the Astros probably stayed away from. It was the
trash cans that did them in – the irony was too brilliant, or hilarious if one looks at it another way, to ignore.

Boos and jabs at away games were the least of it. When the Astros went to play against the Los Angeles Dodgers, the team they had defeated in the 2017 World
Series, fans retaliated by throwing inflatable trash cans onto the field. Others brought tin trash can caps to bang on when the Astros played against their
teams. The phrase “Take the trash out” took a life of its own.
</item 147>

<item 148>
Everton players and fans will be fired up by points penalty, asserts Sean Dyche (The Guardian, 2023-11-24T22:30:32+00:00)
Sean Dyche is confident Everton’s season will not be derailed by their 10-point penalty for breaching Premier League financial rules but has warned his players
that they cannot rely on the club’s appeal to rescue them from another relegation battle.

The Everton manager said he was shocked and aggrieved by an independent commission’s decision to impose the biggest sporting sanction in Premier League history
for a £19.5m overspend in 2021-22. Dyche was ill while on holiday in Dubai when informed of the punishment by Everton’s director of football, Kevin Thelwell. He
described the deduction as both disproportionate and unjust.

Dyche addressed the first-team squad at Everton’s Finch Farm training ground on Friday morning, once they had all returned from international duty. Players
reacted to last Friday’s news by sharing defiant messages on their WhatsApp group.
</item 148>

<item 149>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
The Big Ten is also asserting that they are not actually sanctioning Harbaugh, for whom they have no proof of wrongdoing, but that he "embodies the university
for purposes of its football program." pic.twitter.com/S660G6zQaa — Stewart Mandel (@slmandel) November 10, 2023

Jim Harbaugh suspended for remainder of regular season

The Big Ten has officially announced a suspension for Jim Harbaugh for the remaining three games of the regular season, including the Wolverines' rivalry game
with Ohio State.

In a statement, the Big Ten said Michigan conducted an "impermissible, in-person scouting operation over multiple years."

OFFICIAL: Jim Harbaugh suspended for the remaining three regular season games.
</item 149>

<item 150>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Could Altman have been working with — or against — OpenAI’s patron in secret? If Altman wanted to kill the golden goose by going independent, that might have
activated the board’s fiduciary or otherwise statutory duty. On the other hand, if he was negotiating some other deal, like an acquisition or deeper and more
exclusive integration, it could also have caused the board to bristle, either at the idea itself or at being excluded.

But if Microsoft was as shocked as the rest of us, as one report has it, it could hardly be the kind of high-stakes conspiracy some seem to be hoping for. But
one must assume that Microsoft would say that either way. Even if they’d been working with Altman on some kind of secret plan, they can truthfully say they were
surprised by his firing. (And they “remain committed to our partnership.”)

2. Do they disagree on long-term strategy?
</item 150>

<item 151>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Detroit Lions: Have they fixed their defense?

What I think: The Lions are 11.3 EPA per game better on defense from last season to this season, the second-largest gain for any team since last season. The
schedule has something to do with that, but the 2022 defense was so bad, it couldn’t stop Carolina. Detroit will win the NFC North and return to the playoffs,
which will make this season successful no matter what happens from there. But we won’t find out until the postseason just how much better the defense might be,
because the remaining schedule features so many weak offenses. That includes Chicago twice, Green Bay, Denver and Las Vegas.

Exec comment: “Yes, I do buy them. This is a league full of teams who do not really know who they are week to week. Detroit knows who they are, and they play to
their identity. Anytime you know who you are and play to that style, you have a chance to be dangerous.”
</item 151>

<item 152>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Stream LIVE, or on-demand after, here ???? https://t.co/09W1bq24Ur#OptusSport #PL pic.twitter.com/IcKGdmJv4O — Optus Sport (@OptusSport) December 23, 2023

Manchester United legend Peter Schmeichel lashed the team’s lack of a plan and blasted them for looking slow against the Hammers.

“It was just in many ways irrelevant. There was no plan to it,” he said. “West Ham got an easy win which is a little bit silly to say.

“When I look at the team, I don’t know what the identity of the team is. What is the style of play, what’s the plan?
</item 152>

<item 153>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
London derbies are always full of venom and vigor, but the opening 45 minutes of Tottenham vs. Chelsea on Monday produced one of the greatest train wrecks in
the history of the English top flight.

With repeated refereeing blunders one of the main talking points of the season thus far, a half full of VAR checks and highly scrutinized decisions caused
absolute chaos on the Tottenham Hotspur Stadium pitch.

All told, one red card and four yellow cards were produced by Michael Oliver with help from VAR official John Brooks, while Chelsea saw goals ruled out on an
incredible four separate occasions. It resulted in an incredible 12 minutes of stoppage time, and while many of the decisions were widely analysed as correct,
the lengthy review processes were criticised just as much as the eventual results.

The first half would end level at 1-1, with Tottenham reduced to 10 men, and Premier League fans had plenty to talk about with friends, fans, and coworkers.
</item 153>

<item 154>
Alcoholism, Ayahuasca and the Enlightenment of an N.F.L. Player (The New York Times, 2023-12-15T21:32:52+00:00)
And his angst ran deeper than football.

“I still felt like there was something missing because I have this beautiful house, a beautiful family, everything anyone could ask for,” he says. “I still felt
a sense of unhappiness, a sense of not understanding who I was, and why I was the way I was. A part of me felt guilty just because I was living this way.”

Advertisement

Poyer couldn’t come to terms with why, despite all his shortcomings, he was in such an enviable position. His football journey was improbable. No major college
wanted him until Oregon State came in with a late offer to grayshirt, meaning his scholarship wouldn’t begin until January of his freshman year. He was chosen
in the seventh round of the 2013 NFL draft, came into the league as a cornerback, was cut six games into his rookie season and then had to learn a new position
with a new team.
</item 154>

<item 155>
The airline parts scandal sparking panic and introspection in aerospace (The Sydney Morning Herald, 2023-10-16T20:58:51+00:00)
Loading Following that incident and other bogus parts scandals, Mary Schiavo, who was inspector general at the US Department of Transportation in the early
1990s, ran a campaign against the sale of unapproved aircraft parts and helped secure more than a hundred criminal convictions. She uncovered bogus components
that had been made by manufacturers that had lost their certification to make the parts, old equipment passed off as new, re-labelled defective parts and
outright fakes that were never designed for aviation use. These are largely the categories into which bad parts still fall, she says. Unapproved parts were even
found in part of a fire control system on Air Force One in 1995, she said.

“Literally, if it’s on an aeroplane, it could be fake.” Following her investigation, various reforms came in, including a warning system to flag suspicious
components. “I’ve had cases where counterfeit parts have caused deaths. What’s at stake is the safety of the lives of the flying public.”
</item 155>

<item 156>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
🗣️ "Bet" pic.twitter.com/ENB7O8MyPv — The Sporting News (@sportingnews) November 10, 2023

Michigan announces intention to dispute suspension

Michigan has released a statement expressing frustration with the Big Ten's process and says it plans to seek a court order to block Harbaugh's suspension from
taking effect.

NEWS: Michigan says it intends to seek a court order with Jim Harbaugh preventing disciplinary action from taking effect.



Full statement: pic.twitter.com/p92yUCLsTX — Matt Fortuna (@Matt_Fortuna) November 10, 2023

Big Ten claims no evidence Harbaugh was aware of scheme

While the Big Ten says it's "proven" that an illegal sign-stealing scheme existed, the conference could not prove that Harbaugh knew about it. So, why was
Harbaugh suspended? The Big Ten asserts that, because he is the head coach, he has a responsibility for preventing this kind of scheme from taking place.
</item 156>

<item 157>
Prop Betting - What is a Prop Bet? (Sporting News, 2023-11-06T21:23:22+00:00)
Pros

The lines don’t usually move as fast as other bet types: Prop bet odds are developed based on game lines and totals at sportsbooks, but prop bet lines tend to
adjust more slowly. Let’s say you’re keeping an eye on the New York Jets vs. the Buffalo Bills, and you see the total shift due to an incoming winter storm.
While many bettors will scramble to get their bet in on the ‘under’ before the lines move too much, it’s a good idea to scope out the prop bets for individual
players. The main lines are shifting, but most of the best sports betting sites don’t have the personnel to keep tabs on every possible player, so you could
find value in an ‘under’ on a quarterback’s passing yards because the lines haven’t caught up yet.

Prop bet odds are developed based on game lines and totals at sportsbooks, but prop bet lines tend to adjust more slowly. Let’s say you’re keeping an eye on the
New York Jets vs.
</item 157>

<item 158>
Vermont Sportsbook Promos and Sports Betting Launch News (Sporting News, 2023-09-26T22:53:28+00:00)
These have included variations on the “bet-and-get” welcome offers described above. Fanatics has featured a bet $5, get $200 in Bonus Bets offer before. They
have also structured the same offer differently by inviting new users to make five bets of at least $10 over five days and receive Bonus Bets each time they do,
again totaling $200.

Fanatics Sportsbook has also taken advantage of the company’s other major business as an official sports apparel and gear provider that partners with all the
major leagues and teams. Drawing on that connection, Fanatics has sometimes made a free jersey, or, rather, money to spend in the Fanatics Store, part of a
welcome offer to new users.

We'll stay tuned to see what happens with Fanatics Sportsbook VT.

ESPN Bet Vermont promo code

ESPN Bet Sportsbook has also applied to operate an online sportsbook in Vermont, and so it could soon be among the new online wagering options for Vermont
bettors as well.
</item 158>

<item 159>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The baseball season for the New York teams didn’t turn out to be their most successful one. Both the New York Mets and the New York Yankees failed to make it to
the playoffs and came under scrutiny as the highest spenders in the league. But the level of accounting has come higher for the 27-time winners because of the
highest expectations. The management has comprehended the situation and is actively seeking to make changes for the 2024 season. Be it trimming the squad and
releasing a few players, including superstar Gleyber Torres, they look to bring about changes. But given that they are already short on options, it brings up
the question: Is the move justified?

America’s Favorite Video Today

Although it was a decent season for the second baseman, the lack of consistency brought Torres under scrutiny for changes for the upcoming season. Also, given
he is currently in arbitration with the Yankees, it adds to his trade chances.
</item 159>

<item 160>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
— Pete Thamel (@PeteThamel) November 8, 2023

Tuesday, Nov. 7

Michigan says three other Big Ten schools shared decoded Wolverines signals

While Michigan tries to navigate the storm around its program, the Wolverines are also trying to make one thing clear: they're hardly alone in trying to
decipher opponents' signals.

Michigan has shared evidence with the Big Ten and NCAA showing staff members at Ohio State, Purdue and Rutgers shared intelligence on the Wolverines' signals
prior to last year's Michigan-Purdue Big Ten Championship Game, The Athletic reported.

Documents breaking down Michigan's signals for numerous plays were compiled by Purdue staffers ahead of the game based on information provided by Ohio State and
Rutgers football personnel, the report says. The person who supplied the documents told The Athletic he spent 10 to 12 hours per week trying to decode signals
based on game video and said the practice of sharing decoded signals with other schools is common.
</item 160>

<item 161>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
This team is relatively young. They are scrappy. The fact that they have been there before gives them a chance. I think the quarterback is growing.”

• Cincinnati Bengals: Can Joe Burrow hold up for a full season?

What I think: Burrow is looking healthier over the past two weeks. The bye week comes at a great time for Burrow to get even healthier, but check out the
schedule on the other side: San Francisco, Buffalo, Houston, Baltimore, Pittsburgh and Jacksonville. Cincy still has a second game with the Steelers, plus games
against Kansas City and Cleveland. I’m worried Burrow will wear down against these defenses.

Exec comment: “You cannot always expect Joe Burrow to create magic with a bottom-half offensive line. The line is my concern all the way.”

Advertisement

2. Are teams sometimes going too far playing to win? The Eagles come to mind after falling 20-14 to the Jets.
</item 161>

<item 162>
USC vs. Notre Dame live score, updates, highlights from Week 7 college football game (Sporting News, 2023-10-14T22:00:05+00:00)
8:50 p.m.: This has been a half to forget for Williams. He again throws a pass into double coverage, and is again picked off, this time by Morrison.

There's just something special about 2️⃣0️⃣ in prime time 🤩#GoIrish☘️ pic.twitter.com/uzKZ40XseE — Notre Dame Football (@NDFootball) October 15, 2023

8:48 p.m.: Williams connects with Mario Williams for 10 yards and a first down after missing Washington on a deep ball to start the drive. He then has to throw
the ball away after he gets chased in the backfield by Bertrand.

8:43 p.m. Notre Dame scoring play: Estime makes 'em pay, plowing ahead for two yards and the touchdown to immediately cash the interception in to seven points.
Notre Dame 17, USC 3

8:42 p.m.
</item 162>

<item 163>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
32. Carolina Panthers 1-8 (31)

The Panthers found better defense and special teams to keep them in the game in Chicago, but Bryce Young still can't unlock a limited passing game and the
offensive line and running game hasn't help nearly enough.
</item 163>

<item 164>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Within it, the school warned Big Ten commissioner Tony Pettiti against levying "premature" disciplinary action against Jim Harbaugh and alleged that in-person
scouting and sign-stealing are commonplace across the NCAA.

"The conference should act cautiously when setting precedent given the reality that in-person scouting, collusion among opponents, and other questionable
practices may well be far more prevalent than believed," the letter read.

Michigan also included with the letter "two attached documents of Michigan's offensive and defensive signs allegedly stolen and shared by other Big Ten teams,"
per Yahoo Sports.

Conference awaits Michigan response

The Big Ten expects a formal response from Michigan to the notice of discipline by the end of the day Wednesday, ESPN's Pete Thamel reports. His colleague Adam
Rittenberg adds that a ruling is expected to come down Thursday.

Sources: The Big Ten expects a response from Michigan on the notice of discipline by the end of day on Wednesday. Don’t expect any ruling by the Big Ten on
Wednesday, as they are expected to take time to absorb Michigan’s response.
</item 164>

<item 165>
Michigan State hires Jonathan Smith: Oregon State coach leaves alma mater to take over Spartans job (CBSSports.com, 2023-11-25T23:12:10+00:00)
The 2022 season, which marked the Beavers' first 10-win season since 2006 and highest AP Top 25 finish since 2000, resulted in a contract extension for Smith
through February 2029 that bumped his annual salary to $4.85 million. Oregon State then started the 2023 season 8-2 before dropping back-to-back games against
Washington and Oregon.

Earlier in the week, Oregon State athletic director Scott Barnes called it the "No. 1 priority" to reach a contract extension with Smith as speculation of this
move began to grow. In a statement Saturday after Smith's departure was finalized, Barnes thanked him for his efforts at Oregon State as the Beavers now embark
on the search for Smith's replacement.

"Coach Smith and his staff worked tirelessly to rebuild the culture at Oregon State, both on the field and in the classroom," Barnes said.
</item 165>

<item 166>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
We (the Big Ten head coaches) want something done now. I don’t think people understand the advantage that what they’re (allegedly) doing gives you. People
think, ‘OK, now that everybody knows, we all can just move on.’ Like, ‘now, it’s fair.’ Well, no, it isn’t. Not at all. This changes the way you operate. A lot
of teams have been doing things a certain way for years. Now, it’s forcing you to teach your players a whole new way to communicate just for them. People think
that this is just advanced scouting. This was damn near espionage.”

A third Big Ten head coach told The Athletic that this is “one of the most egregious breaches in the spirit of the game” he’s ever heard of.

“They (Michigan) have been manipulating the game and cheating the game for two-and-a-half years.
</item 166>

<item 167>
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
</item 167>

<item 168>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
MORE: Why Jim Harbaugh won't find refuge in the NFL

It was reported earlier in the week that coaches were putting pressure on the Big Ten to hit Michigan with some form of punishment, with Purdue's Ryan Walters
publicly calling for action and claiming the allegations are no longer simply allegations.

Harbaugh was already suspended three games at the start of the season, in a ban imposed by the school itself in an attempt to ward off a separate NCAA
investigation.

Friday, Nov. 3

Suspended football analyst Connor Stalions resigns

Michigan football analyst Connor Stalions, the focus of the NCAA's investigation, resigned on Friday night, the university confirmed.

Statement from Michigan (confirming earlier reports that Connor Stalions is no longer with the program): "Connor Stalions resigned his position with Michigan
Athletics this afternoon. We are unable to comment further regarding this personnel matter."
</item 168>

<item 169>
Moneyline Betting - What is the Moneyline and How Does it Work? (Sporting News, 2023-11-01T21:25:48+00:00)
Sometimes, the initial odds set by oddsmakers may be perceived as offering value to bettors. In such cases, heavy betting on one side might indicate that the
initial odds were potentially "off," prompting an adjustment. Event Dynamics: For live betting, where bets are placed while the event is in progress, the
evolving dynamics of the match can lead to frequent changes in the odds.

Sportsbooks adjust moneyline odds to ensure they remain profitable, balance their book, and reflect the most current information about the event.

Related Pages:
</item 169>

<item 170>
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
</item 170>

<item 171>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Who is the good guy? Who is the villain? Ohio State and Michigan locked in their answers a long time ago. More than 17 million people watched last year's
matchup – a 45-23 Michigan victory where Stalions' involvement continues to be scrutinized through a double-barrel Big Ten and NCAA investigation. Big Ten
commissioner Tony Petitti's ruling sent a shockwave through the conference Friday, mainly because the third game means Harbaugh will not be on the sideline for
The Game. Early forecasts say 20 million will tune in for The Game this year.

Will Harbaugh really not be there? That is for the courts to decide, but Moore’s comments suggest Harbaugh, president Santa Ono and athletic director Warde
Manuel are on a united front; consequences be damned in 2024 and beyond.

In the short term? The College Football Playoff committee could slide Michigan up to No. 2 now, and the debate with the Buckeyes and No.
</item 171>

<item 172>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Soccer’s own messaging. Crocker, in a September meeting with U.S. reporters along with Cone and U.S. Soccer CEO J.T. Batson, said he hoped to have a new head
coach in place by December.

But the initial contact with Hayes was made a couple of months ago, early into the search, with all three top-level executives from U.S. Soccer involved in
those talks. The trio also described the interview process to journalists in that September meeting – a U.S. soccer statement describes it as involving
“psychometrics and abstract reasoning tests, in-depth discussions of strategy, coaching philosophy and the current player pool, as well as evaluation on the
reactions to pressure, culture-building and interactions with players and staff.” USMNT coach Gregg Berhalter went through a similar process, including an
abstract reasoning test, when he was re-hired by Crocker earlier in 2023.
</item 172>

<item 173>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Will Harbaugh be on the field before the end of the regular season? The Big Ten made a Friday ruling that will prohibit Harbaugh from being on the field for the
final three regular-season games as a result of the in-person scouting and sign-stealing scandal that led to the resignation of staffer Conor Stallions. ESPN
reported there will be a temporary restraining order hearing on Nov. 17 that will answer that question.

On the field, Michigan answered the question about its College Football Playoff. Sort of. The Wolverines proved they could beat Penn State (8-2, 5-2) in a
20-yard box. Neither team completed a pass of 20 yards or more. Michigan trailed 3-0 after the first quarter. The Wolverines had eight carries for 10 yards, and
Penn State's Abdul Carter set the tone with a jarring hit on Blake Corum that nearly resulted in a fumble.

Michigan took control with the running game.
</item 173>

<item 174>
The obsessive tormenter who made professors’ lives miserable (The Verge, 2023-10-25T13:00:00+00:00)
”Vassars going to get an email.” ”GMU will get an email…” Sinha told his wife. He also alerted Tan. All three of them would need to notify their department
chairs and administrations at Hofstra, George Mason, and Vassar about S. and any potential false allegations that may be headed their way.

The internet has amplified so much of this behavior, making it easier for someone to become a stalker and easier for anyone to be stalked.

tIt turned out Twitter was not the only place where S. was writing. Comments extended to Instagram and Facebook, where some of S.’s friends supported her
online, commenting or liking her posts. On February 23rd, 2020, S. wrote on Facebook: “I filed a report that I was being harassed, stalked, defamed and studied
by my professor and all I got was a joke of an investigation and this stupid legal warning.” She continued: “The university is gaslighting me.
</item 174>

<item 175>
Michigan State hires Jonathan Smith: Oregon State coach leaves alma mater to take over Spartans job (CBSSports.com, 2023-11-25T23:12:10+00:00)
"All of Beaver Nation should thank him for the lasting legacy he has left to his alma mater and wish him and his family nothing but the best moving forward."

Smith held multiple assistant jobs from 2002-17 before returning to his alma mater as coach in 2018. Smith spent six seasons as an assistant under former
college football coach Chris Petersen, first as Boise State's quarterbacks coach from 2012-13 and then as Washington's quarterbacks coach and offensive
coordinator from 2014-17. His time in Seattle included a Pac-12 title and College Football Playoff berth for Washington during the 2016 season.

Smith's exit from Oregon State comes at a point where the Beavers face much uncertainty as the Pac-12 prepares to lose 10 of its 12 members ahead of the 2024
season. Oregon State and Washington State are the only schools in the conference that have not been picked up by other power leagues.
</item 175>

<item 176>
Moneyline Betting - What is the Moneyline and How Does it Work? (Sporting News, 2023-11-01T21:25:48+00:00)
This includes your initial $10 wager, along with a profit of $15.30.

It's essential to note that this calculation gives you the total payout, not just your earnings. If you're keen on tracking your profits from betting, remember
to subtract your original stake from the payout to get an accurate figure.

Why do moneyline odds change?

Lines at the best sports betting apps change quickly due to two primary reasons:

Public betting

New information

Before setting odds for an event, oddsmakers gather extensive data. Once they finalize the odds, they release them to the public.

As a bettor, you can bet immediately or wait for potential shifts in the odds, although predicting these shifts is challenging.

For instance, when examining odds for the next Super Bowl champion released shortly after the previous Super Bowl, these odds are based mostly on the recently
concluded season.

As the new season approaches and teams make changes, odds adjust based on perceived championship chances. As games progress, lines continue to evolve based on
team performances.

Public betting can also sway lines.
</item 176>

<item 177>
How Did the Houston Astros Cheat in 2017? Everything to Know About a Dark Moment in MLB History (Essentially Sports, 2023-10-22T21:30:14+00:00)
Indeed, who would refuse such an offer?

Of course, not everyone had been comfortable with what the Astros were doing behind the scenes, like Mike Fiers. Of that original team, four are still in
Houston – Jose Altuve, Alex Bregman, Lance McCullers Jr., and Justin Verlander. What makes fans ponder their extreme methods is how genuinely skilled each is.
Yet they participated, willingly or unwillingly, in the biggest baseball scandal in recent years.

Is the Inquiry Still On?

After the Jan. 13, 2020 declaration, not much came from Manfred. Other than suspending the front office, MLB fined the Astros $5 million, the maximum amount,
and made them forfeit first and second-round draft picks. For better or for worse, the inquiry is over.

How Did the MLB World See This Entire Case?

Needless to say, cheating is never taken in a positive light.
</item 177>

<item 178>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
The win was far from impressive.

devastated. heartbroken. In so much disbelief rn, I wish my leg broke earlier in the season so y’all could see this team is much more than the quarterback. I
thought results matter. 13-0 and this roster matches up across any team in those top 4 rankings. I am so sorry. Go Noles! — Jordan Travis (@jordantrav13)
December 3, 2023

The committee, knowing it was going to unjustly break someone’s heart, decided to break Florida State’s. In that room on Saturday night, the committee members
decided the Seminoles weren’t good enough for us.

Advertisement

That’s not what sports are supposed to be about. And with the four-team CFP era ending after this season, fans will be viewing it as a broken system that needed
to be changed rather than the first frontier of the modernization of the sport.
</item 178>

<item 179>
Michigan’s Rivals Fume About Sign-Stealing: ‘This Was Damn Near Espionage’ (The New York Times, 2023-11-03T22:07:31+00:00)
Stalions bought tickets to games in at least seven Big Ten stadiums before those teams played the Wolverines over the past three seasons, including the 2023
season, sources told The Athletic last month. Purchasing the tickets is not a violation of NCAA rules, but using them to scout and record other teams would
violate the rules, prohibiting in-person, on-campus scouting and the audio or video recording of signals.

“They aren’t allegations. It happened,” Purdue coach Ryan Walters said Thursday night on his radio show ahead of Saturday’s game against the Wolverines.
“There’s video evidence. There’s ticket purchases and sales you can track back. We know for a fact they were at a number of our games. We’ve had to teach our
guys a new language.”

On Monday, coach Jim Harbaugh met with reporters and said “the people that know us the most think the most of us” as Michigan faces the NCAA investigation. He
has denied knowledge of the alleged scouting.
</item 179>

<item 180>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
She said that reporters abstaining from writing on his comments would be akin to "protecting players from themselves."

She also went on to say that what Arcia said wasn't a slur or hateful, and added the only reason anyone was concerned about it was because "they know it would
motivate Harper to beat [the Braves]. Which implies the Braves do not feel they can handle a motivated Bryce Harper and are willing to suggest that is why they
lost the other day."

"I didn't say something sooner because I thought this was overblown," Janes continued. "And frankly, I thought it wouldn't help. But I am genuinely disgusted by
the way some media members are acting like a reporter was in the wrong for this. He wasn't.

"And if the Braves let this be the story of their series, that's on them. Win and it goes away. Period."
</item 180>

<item 181>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The hardcore football fans are pretty much done with the NFL harping about Travis Kelce and Taylor Swift. Reality TV star Rachel Lindsay, a longtime NFL fan,
recently slammed the “obnoxious” coverage, highlighting the “exhausting” uptick in Swifties obsessing over football. But that’s just one example of how fans are
finding this fixation a little too disrespectful towards the sport.

America’s Favorite Video Today

From the league’s humble beginnings in 1920 to the $18 billion juggernaut that it is today, the ride has been rocky with more than just a few small bumps along
the road. But with the ambitious target that NFL Commissioner, Roger Goodell, has set for 2027, is there a new strategy in the 104-year-old league’s master plan
to dominate the world sporting scene?

Why the ‘Traylor’ saga will be the key to Roger Goodell’s $27 billion target?
</item 181>

<item 182>
X (formerly Twitter) is worst for disinformation, per EU analysis (TechCrunch, 2023-09-26T13:02:43+00:00)
Under Musk, X has pushed the use of an existing crowdsourced fact-checking feature (rebranded as Community Notes) which essentially seeks to outsource the issue
to a hands-length process of aggregating views from platform users, some of which may be appended as contextual notes to dubious tweets. At the same time the
erratic billionaire has set about removing signals Twitter users were previously able to rely on to help assess the quality of information tweets contained,
such as removing state-affiliated media labels from propaganda outlets and replacing legacy account verifications with pay-to-play.

X was contacted for a response to the EU’s analysis of the ratio of disinformation it’s spreading. It replied with an automated email reading: “Busy now, please
check back later.”
</item 182>

<item 183>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
We are unable to comment further regarding this personnel matter." — Jesse Dougherty (@dougherty_jesse) November 4, 2023

In a statement, Stalions' lawyer said that his client hoped to avoid creating more distractions for Michigan and denied that any Wolverines staffer "told anyone
to break any rules."

MORE: Who is Connor Stalions?

Stalions is accused of buying numerous tickets to scout future opponents in-person, which is against NCAA rules. The NCAA is also investigating the possibility
that Stalions appeared on Central Michigan's sideline in Chippewas gear for a game against Michigan State.

Stalions was suspended by Michigan when the news of his alleged involvement first broke.
</item 183>

<item 184>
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
</item 184>

<item 185>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
ET flight looms.

Michigan's administration has not heard from the Big Ten as of this hour, per sources. The team will begin its preparations to leave for Penn State around 1
p.m. ET. Really going down to the wire with any discipline, which, as several sources noted, isn't really fair to players. — Adam Rittenberg (@ESPNRittenberg)
November 10, 2023

Harbaugh still expected to fly to State College

Dinich reported earlier on Friday that punishment to Michigan could come around the time the team is expected to get on a plane and fly to Pennsylvania for its
game against Penn State. But regardless of when the punishment is announced, Harbaugh's attorney, Tom Mars, reportedly told ESPN the coach will be headed to
State College.

"I'm confident he's going to be on that plane one way or another," Mars reportedly told ESPN.
</item 185>

<item 186>
Totals Betting - What is an Over/Under Bet? (Sporting News, 2023-11-01T22:08:31+00:00)
Bookmakers adjust the line to balance the action and protect themselves from potential losses.

One of the most common reasons for line movement is a significant amount of money being wagered on one side (either over or under). Bookmakers adjust the line
to balance the action and protect themselves from potential losses. Injury Updates: If a key player is injured or unable to play, this can influence the
expected total score, leading bookmakers to adjust the line accordingly.

If a key player is injured or unable to play, this can influence the expected total score, leading bookmakers to adjust the line accordingly. Weather
Conditions: In outdoor sports, weather can play a significant role. For example, heavy rain or snow in a football game might lead to expectations of a
lower-scoring game, causing the line to move down.

In outdoor sports, weather can play a significant role. For example, heavy rain or snow in a football game might lead to expectations of a lower-scoring game,
causing the line to move down.
</item 186>

<item 187>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
"Thanks to all the reporters, journos, baseball twitter weirdos, acquaintances and friends who had my back over the last 48 hours," Mintz wrote. "And also, of
course, the BBWAA. Community feels good, humbled to be a part of this one. Now, let's enjoy some ball."
</item 187>

<item 188>
NFL awards odds: Six longshots bettors should consider for MVP, OPOY, DPOY and more (Sporting News, 2023-12-05T20:45:25+00:00)
Not only has he produced at a high level, but his play has been instrumental in the Vikings turning things around after a 1-4 start.

He may not have the name recognition that Parsons, Garrett and Watt have, but he has played as well, if not better, this season. If he can continue to produce,
he at least deserves to be in the conversation, if not win.

Coach of the Year

Current favorite: Dan Campbell +200 (via DraftKings)

Longshot: Sean Payton +2200 (via DraftKings)

Campbell has done a tremendous job with the Lions, but it is fair to wonder if he's the betting favorite because of how well he has done his job this season or
over the last two. This year, the team benefited from the groundwork laid last season.

If there were a reward for the best coach over two seasons, he would deserve it. As for this season, not so much.
</item 188>

<item 189>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
It’s very easy to fathom why the committee couldn’t choose between Alabama and Texas. Alabama is a one-loss SEC champion that beat Georgia on Saturday, ending
the Bulldogs’ 29-game winning streak. Texas, a one-loss Big 12 champion, beat Alabama by 10 points in Tuscaloosa in September.

Many fans were hoping that the SEC would be left out entirely for the first time, but the committee — charged with picking the “best teams” — couldn’t ignore
what the ultra-talented Crimson Tide accomplished. But if Alabama goes, how could the committee leave the team out that beat it?

It couldn’t.

This is probably the path of least resistance. Outside of Florida State fans, the general population will move on convinced that the Playoff semifinals will be
more entertaining with more high-level teams. The best teams, as they say, won out.

The problem with choosing the best is that it’s entirely subjective and ultimately misleading given this is a sport that routinely features unpredictable
results and unforeseen runs.
</item 189>

<item 190>
Line Shopping in Sports Betting - How to Find the Best Odds (Sporting News, 2023-11-06T22:21:05+00:00)
Line shopping is the key that unlocks the best odds and lines at top sports betting sites.

The process is as simple as checking the lines and odds for your prospective bet at multiple online sports betting sites. The result is quite often better odds
and improved lines.

What is line shopping, and why is it worth your time? Find the answers below in our complete guide to line shopping.

How do sportsbooks set odds and lines?

The best sportsbooks employ oddsmakers and oddsmaking services to set their lines and odds.

Other sports betting apps simply copy those lines. The oddsmakers and oddsmaking services use computer models and algorithms that consider analytics,
statistics, injury and roster news, performance, matchup data, and more to develop the lines and odds.

Betting lines and odds are then subject to change based on the betting public’s reaction and any additional information that comes to light ahead of the game.
Sportsbooks will move the line or change the odds if the public bets heavily on one side.
</item 190>

<item 191>
NFL power rankings: Lions, 49ers level up; Texans jump Bengals, Bills; Jets, Patriots sink to bottom for Week 11 (Sporting News, 2023-11-13T21:54:00+00:00)
Their defense should be getting a little better to support their often explosive offense. They should feel good about a Week 11 rebound vs. the Raiders.

7. Pittsburgh Steelers 6-3 (9)

The Steelers are playing the way Mike Tomlin wants, with the running game rolling to big totals with Jaylen Warren and Najee Harris and the defense doing what
it needs, more so vs. pass than run, in key moments. You can't argue with the overachieving results.

8. Cleveland Browns 6-3 (10)

The Browns proved they can win games with defense in another way, with big plays. They also have more offensive pop when Deshaun Watson plays well and the
running game doesn't slump. Their playoff hopes look much better after their stunning comeback vs. the Ravens.

9.
</item 191>

<item 192>
Michigan sign-stealing scandal news: Latest updates on possible Jim Harbaugh suspension from NCAA cheating investigation (Sporting News,
2023-11-06T23:58:04+00:00)
Michigan noted that regarding evidence, there is nothing it is aware of to claim athletics personnel at Michigan committed the allegations, and said the rule
pertaining to electronic recordings of games is limited to the use of field equipment used by the institution for the game it is currently playing. It also said
Michigan has not seen much evidence, but rather has just heard a summary of second- and third-hand information.

The letter also said given the use of sign decoding by other universities, there is little reason to believe Stalions' efforts proved meaningful, and pointed
out the teams' average margin of victory since Stalions was suspended. It said the information obtained is "at most a reflection of information that teams can
and easily do obtain through public and permissible sources," and because of that it is "highly dubious" that Stalions' observations would have a "material
effect on the integrity of the competition."
</item 192>

<item 193>
Michigan State hires Jonathan Smith: Oregon State coach leaves alma mater to take over Spartans job (CBSSports.com, 2023-11-25T23:12:10+00:00)
Four Pac-12 members -- USC, UCLA, Washington and Oregon -- will join Smith in the Big Ten next fall.

Can Smith turn the Michigan State program around?

The task now for Smith is revitalizing a Michigan State program that has struggled to field consistent success in recent seasons. After winning 10 or more games
six times in a span of eight seasons under former coach Mark Dantonio from 2010-17, the Spartans have only won more than seven games in a season once since
then, finishing 11-2 under Tucker's second year at the helm in 2021.

What seemed to be a breakthrough season for Tucker in 2021 earned him a 10-year contract extension worth $95 million, but Tucker's remaining tenure in East
Lansing was all downhill afterwards. Michigan State regressed to 5-7 in 2022 before allegations of sexual harassment surrounding Tucker against rape survivor
and activist Brenda Tracy emerged just two games into the 2023 season.
</item 193>

<item 194>
Michigan didn't need Jim Harbaugh against Penn State, but Ohio State is a different game (Sporting News, 2023-11-11T21:32:44+00:00)
Did Michigan really need Jim Harbaugh on Saturday?

Perhaps the result provides the short-term answer. No. 3 Michigan beat No. 10 Penn State 24-15 at Beaver Stadium on Saturday. The Wolverines threw one pass in
the second half – and that didn't even technically count – in a risk-averse game plan under acting coach Sherrone Moore. The defense smothered the Nittany
Lions, and that will lead to more buildup ahead of the showdown with No. 1 Ohio State on Nov. 25.

Then Moore let it all there in the Fox postgame interview with Jenny Taft. Even if the answer is no, Harbaugh was ever-present.

"I want to thank the Lord and I want to thank Coach Harbaugh," Moore said. "I f------ love you man. I love the s--- out of you, man. I did this for you, for
this university, the president, our AD.
</item 194>

<item 195>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
And all the effort is showing.

According to Joe Pompliano, “The NFL will bring in $20 billion in revenue this year, more than the Premier League, La Liga, Bundesliga, Serie A, and Ligue 1
combined.” Coming to the strategy part, a curious mind would perhaps think can they take a leaf out of the NBA’s playbook and reinvigorate its appeal as it aims
to conquer international audiences?

Can the NFL take a leaf out of the NBA’s grisly past and glorious recovery?

The NFL is already the world’s richest league. Calling it an incredible feat would be a gross understatement. Consider this: the English Premier League, which
is broadcast in over 212 territories, has a revenue of just $6 billion, while football games are primarily viewed in America only. However, the NFL does not
just want to stop at $18 billion.
</item 195>

<item 196>
Michigan State hires Jonathan Smith: Oregon State coach leaves alma mater to take over Spartans job (CBSSports.com, 2023-11-25T23:12:10+00:00)
"As I start this next chapter of my coaching career, I want to first thank all the players, coaches and colleagues I have worked with the last six years," Smith
said in a statement posted to social media. "I will cherish the memories and friendships. I also want to express my deepest gratitude to the people of
OSU/Corvallis for your support. When I first arrived as a freshman college student, I had no idea the opportunities and relationships this community would
provide for me and my family. The collective impact you have made makes it impossible to thank everyone individually, but I am forever grateful."

Oregon State left in dust amid uncertain future

Although Smith narrowly finished below. 500 in six seasons at the helm in Corvallis, Oregon, the Beavers made clear progress during the back half of his tenure.
Smith guided Oregon State to seven victories in 2021 after the program went 9-22 during his first three years.
</item 196>

<item 197>
Travis Kelce admits the NFL is overdoing it with their Taylor Swift coverage (The Independent - Life and Style, 2023-10-04T19:58:00+00:00)
Per a Deadline report, NBC accumulated an average of 27m viewers, with a total of 29m tuning in during the second quarter.

“That’s gotta be an NFL record right there,” Jason told his younger brother, as he noted that about two million viewers were estimated to be female. “I think a
few of them might have been there for Deadpool and, uh, Taylor.”

In the YouTube comments under the New Heights video podcast, fellow fans shared their opinions on the NFL’s coverage. “I agree the NFL needs to calm down.
Pissing off football fans is not how you repay your boi [sic] for all he’s done for the sport,” one person wrote.

Another remarked: “Pity Taylor. All she ever wanted was to watch the football game. Now she’s being blamed and hated left and right.”

“The NFL needs to seriously tone it down and let Trav and Tay explore this beautiful thing they have going on in peace,” someone else said.
</item 197>

<item 198>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Eagles come to mind after falling 20-14 to the Jets.

Most would agree teams have gotten smarter in their handling of fourth-down situations, going for it when it makes sense, instead of punting almost out of
habit. Making the aggressive play to win can absolutely be the smart play, regardless of results. It’s progress when teams seriously wrestle with these
questions, not just on fourth down, but in all aspects of their strategy.

But when the Eagles tossed a killer interception on third-and-9 from their own 46-yard line while protecting a 14-12 lead against the Jets with two minutes left
in the fourth quarter, a longtime NFL exec reached out with a question: “Have we come too far with coaches wanting to ‘win’ the game instead of sometimes being
more traditional?”

His point: Philadelphia could have run the ball on third-and-9, then punted from around midfield.
</item 198>

<item 199>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
“Not consistently candid” is a very diplomatic way of saying Altman lied.

It’s possible that Altman — and potentially OpenAI President Greg Brockman, who stepped down as chairman simultaneously, then resigned — wanted to make a bold
move that he knew the board would not like. It’s not uncommon for these deals to be hammered out quietly in smoke- (or vape-) filled rooms and then presented as
a fait accompli, but if it was controversial enough and the board found out about these maneuvers, it could be fuel for an ouster.

But what kind of deal would be big and dangerous enough for a summary dismissal of the CEO and famous face of the company? The man was onstage two weeks ago; I
just talked with him! What could have happened since then?

Few would be shocked if Microsoft, which is deeply, deeply embedded in OpenAI as an investor and customer, is a factor here. Could Altman have been working with
— or against — OpenAI’s patron in secret?
</item 199>

<item 200>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
"That's taking away from true reporters and true journalists. Where were you on the random Tuesday in April in Cincinnati when this team was playing in
Cincinnati? Where were you on a rain delay, and you have to sit in the press box for all of this time? It's ridiculous."

"And then some jackoff comes in at the end of the season that gets a credential, God only knows why. And the clubhouse is a sacred space." Alanna Rizzo went off
on Jake Mintz's clubhouse reporting on MLBN's "High Heat" Thursday. pic.twitter.com/6dooqeLPnh — Awful Announcing (@awfulannouncing) October 12, 2023

Rizzo's comments immediately drew heat from the baseball journalism world, including from Janes, who posted a thread defending Mintz. Janes reported that
cameras and recorders were recording, and that Arcia yelled the comments while they were recording and with more than a dozen reporters around.
</item 200>
=== END ITEM id=1e280662cbd342c8 ===
