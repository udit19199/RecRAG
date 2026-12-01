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

=== ITEM id=406510e41854403f ===
Gold sentences and facts:
Sentence 0: Erik ten Hag is a top coach from Ajax but they need a top blueprint not only for now but for the next five years, and work towards that, and sometimes on that journey there are hard moments when you don't get the right results, even though you're doing the right things.
  Fact 0.0: Erik ten Hag is a top coach from Ajax.
  Fact 0.1: The party referred to as they needs a top blueprint not only for now but for the next five years.
  Fact 0.2: The party referred to as they needs to work towards that blueprint.
  Fact 0.3: On the journey toward that blueprint, there are sometimes hard moments when the party does not get the right results.
  Fact 0.4: The hard moments happen even though the party is doing the right things.
Sentence 1: Manchester United are out of Europe altogether after a limp display against Bayern at Old Trafford, where Kingsley Coman sealed a 1-0 win for Thomas Tuchel's side.
  Fact 1.0: Manchester United are out of Europe altogether.
  Fact 1.1: Manchester United's exit followed a limp display against Bayern at Old Trafford.
  Fact 1.2: Kingsley Coman sealed a 1-0 win for Thomas Tuchel's side.
  Fact 1.3: Kingsley Coman's goal was the one that sealed the 1-0 win.
  Fact 1.4: The 1-0 win was for Thomas Tuchel's side.

Retrieved items:
<item 1>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 1>

<item 2>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
29 Galatasaray 3-3 Manchester United Nov. 29 Bayern Munich 0-0 FC Copenhagen Dec. 12 FC Copenhagen 1-0 Galatasaray Dec. 12 Manchester United 0-1 Bayern Munich

Group B

Team GP W D L GD P Arsenal (Q) 6 4 1 1 +12 13 PSV (Q) 6 2 3 1 -2 9 Lens 6 2 2 2 -5 8 Sevilla 6 0 2 4 -5 2

Arsenal finished top of the pile and their 6-0 thrashing of Lens on matchday five confirmed them as winners of Group B.

PSV's comeback win over Sevilla meant have also qualified thanks to Lens' defeat. The Ligue 1 side beat their LaLiga opponents 2-1 to make sure of a Europa
League berth as PSV and Arsenal played out an entertaining 1-1 draw.
</item 2>

<item 3>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
This was a move mainly influenced by the fact Raine had managed to broker a deal with Todd Boehly to commit to invest £4.5bn to take control of Chelsea, giving
the Glazers grand ideas they could rake in as much as DOUBLE for a global sporting institution like United.

After several rounds of bidding, it quickly became clear the race for United was a straight shootout between Oldham-born Ratcliffe, who had previously offered
£4bn to buy Chelsea, and Qatari Sheikh Jassim bin Al Thani, who also professed to being a lifelong Red Devils fan and set up the ’92 Foundation’ in tribute to
the famous class of ’92 of David Beckham and company.
</item 3>

<item 4>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Benfica 6 1 1 4 -4 4 4. RB Salzburg 6 1 1 4 -4 4

Real Sociedad and Inter Milan dominated Group D and could not be separated as they shared a 0-0 draw at San Siro. That left the Basque side top of the pile on
goal difference.

Salzburg had their Europea League destiny in their own hands but crashed out as an Angel Di Maria-inspired Benfica ran out 3-1 winners in Austria. Roger
Schmidt's side progressed on goals scored, with Arthur Cabral's stoppage-time strike proving decisive

Results

Date Fixture/Result Sept. 20 Real Sociedad 1-1 Inter Milan Sept. 20 Benfica 0-2 RB Salzburg Oct. 3 RB Salzburg 0-2 Real Sociedad Oct. 3 Inter Milan 1-0 Benfica
Oct.
</item 4>

<item 5>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
What is the style of play, what’s the plan?

“He needs to take a step back, ten Hag, and say what do I need to do with these players I have available in order to first of all stop leaking goals, because
that’s a problem, and secondly, score goals – how do I get the next goal? Four games without a goal, it’s a long time.”

Advertisement

DEADLOCK BROKEN! West Ham lead against Manchester United! ????



That assist from Lucas Paquetá though… ????



Stream LIVE, or on-demand after, here ???? https://t.co/09W1bq24Ur#OptusSport #PL pic.twitter.com/Qqq7zugQmj — Optus Sport (@OptusSport) December 23, 2023

Ten Hag tried to put a positive spin on the performance by claiming to BBC that they were the better side before the first goal.
</item 5>

<item 6>
The Soccer Star on the Verge of Breaking an 89-Year-Old Record (The New York Times, 2023-11-17T21:47:19+00:00)
They are, at least, likely to qualify for the play-offs, and therefore will have two must-win games in March to secure their first major tournament appearance
since 2000 — the summer when Haaland was born. But there’s been little in recent performances to think Norway will breeze through those play-offs.

Juve’s individual record will soon be surpassed, but captaining his side to a bronze medal at the Olympics may stand as his nation’s greatest achievement for
much longer.

GO DEEPER Erling Haaland is phenomenal - so why hasn’t he made Manchester City better?

(Top photo: Sebastian Widmann – UEFA/UEFA via Getty Images)
</item 6>

<item 7>
Man United vs Fulham: Red Devils determined to get back to winning ways in PL (Insidesport, 2023-11-03T21:58:48+00:00)
On the other hand, Antonee Robinson, Tim Team, and Bernd Leno will be joining the team again to help them hold the fort in the back.

Manchester United Premier League Form

L W L W W L

Manchester United Form in All Competitions

L W W W L L

Fulham Premier League Form

W D L W L D

Fulham Form in All Competitions

W L W L D W

Match Details

Match – Man United vs Fulham

Date – 4th November, 2023

Time – 6:00 PM IST

Live Telecast – Premier League’s rights are owned by the Star Sports Network. Hence the matches will be broadcast on various Star Sports channels. The fans will
get to watch English commentary on Star Sports Select and apart from that regional fans will also get the opportunity to watch the match in their favorite
language.
</item 7>

<item 8>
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
</item 8>

<item 9>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
Bayern Munich have their first game back against Mainz on Saturday, as does much of the Bundesliga.

"I don't know if I'd be interested in playing against Mexico in America before [the Euros hosted] in Germany," said Bayern Munich manager Thomas Tuchel prior to
the international break. "I don't know if anyone can explain this in a way that I can understand. I don't know who decided it, but it has been decided.

"There is a difference between a busy schedule and everything away from home and in different time zones. This is at the end of the endurance. No coach in the
world at this level will say otherwise."

"I don't understand the trip to the USA — for a variety of reasons," said former Germany international Lothar Matthaus to German outlet Bild back in the summer.
"I would have tried to create a good atmosphere in Germany before the Euros.
</item 9>

<item 10>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Galatasaray knew that if they beat Copenhagen at Parken they would go through but Lukas Lerager scored the only goal in a 1-0 win for the hosts

Manchester United are out of Europe altogether after a limp display against Bayern at Old Trafford, where Kingsley Coman sealed a 1-0 win for Thomas Tuchel's
side.

Results

Date Fixture/Result Sept. 20 Galatasaray 2-2 FC Copenhagen Sept. 20 Bayern Munich 4-3 Manchester United Oct. 3 Manchester United 2-3 Galatasaray Oct. 3 FC
Copenhagen 1-2 Bayern Munich Oct. 24 Galatasaray 1-3 Bayern Munich Oct. 24 Manchester United 1-0 FC Copenhagen Nov. 8 Bayern Munich 2-1 Galatasaray Nov. 8 FC
Copenhagen 4-3 Manchester United Nov. 29 Galatasaray 3-3 Manchester United Nov.
</item 10>

<item 11>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
70th minute: GOAL! 2-1 United! And it's McTominay who has a brace! It's a great ball to the back post by Garnacho and McTominay meets the header from inside the
six-yard box. He's in terrific goalscoring form and becomes United's top scorer this season.

69th minute: Antony tries one of his trademark curling efforts from the right after cutting in on his left but it's wide of the goal.

62nd minute: Penalty appeal for United! Shaw rockets an attempt goalwards and it looked as though Colwill may have blocked it with his hand. VAR took a quick
look and play continues.

61st minute: Antony's trivela is deflected for a corner, it may have been going wide.

54th minute: Unfortunately for Garnacho, lightning doesn't strike twice. His latest acrobatic effort is well wide of the goal.
</item 11>

<item 12>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
“Sometimes players need time, they’re human beings, they need to settle, Sonny had a great track record at Hamburg and Leverkusen but there was this narrative
that started to grow internally and externally that he wasn’t a good finisher.

6 Mitchell is becoming an increasingly recognisable face

“I remember telling a coach ‘you’re wrong, his history shows in two different clubs he’s a very astute finisher off both sides’.”

Mitchell remains good friends with Rangnick from their time together at Leipzig, and last season made headlines when he was spotted at a youth team game while
the German was interim coach at Man United.

So astute is Mitchell in his observations, he even laid out a blueprint for United's success while at Monaco.

“I think context is important to measure what Manchester United's current situation is, but I think they do need to get to the point of really putting down what
Manchester United needs to be in the modern game,” he explained.

"We are a long time from the Sir Alex Ferguson era.
</item 12>

<item 13>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
After all that pressure, all that tender hope, it looked a bit like a training goal.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

And that was pretty much that. From here United’s season continues to narrow. They can’t win the league now, can’t win the Champions League, can’t win the
Carabao Cup.
</item 13>

<item 14>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
14 MID Pascal Gross Brighton (ENG) 2 0 MID Ilkay Gundogan Barcelona (SPA) 69 17 MID Jonas Hoffman Bayer Leverkusen 22 4 MID Joshua Kimmich Bayern Munich 80 6
MID Jamal Musiala Bayern Munich 23 1 MID Leroy Sane Bayern Munich 55 13 MID Florian Wirtz Bayer Leverkusen 10 0 FWD Kevin Behrens Union Berlin 0 0 FWD Niklas
Fullkrug Borussia Dortmund 9 7 FWD Kai Havertz Arsenal (ENG) 39 13 FWD Thomas Muller Bayern Munich 123 45

Julian Nagelsmann tactics, style of play

Through his time at Bayern Munich, Julian Nagelsmann preferred a 4-2-3-1 formation with Joshua Kimmich and Leon Goretzka holding down the lynchpin central
midfield spots.
</item 14>

<item 15>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
I think that shows you that there's a lack of balance in the team at the moment.

"Yes they can get goals and yes they are attacking at will and creating chances, many of them coming through Bruno. But I think defensively, they just made
mistakes, I think the goalkeeper today has to hold his hands up and say, 'Yep, I was at fault for a couple of goals.

"He should do better. But, I think the manager will be scratching his head and thinking, 'The game plan first-half worked perfectly,' and then all of a sudden
they score a goal, it changes the dynamic of the game.

"They were 2-0 up, 2-1, and you're thinking, 'Wow, I set the team up perfectly well, they execute it but then a mistake cost us,' and at 3-1, the same again.
</item 15>

<item 16>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Sign up to Miguel Delaney’s Reading the Game newsletter sent straight to your inbox for free Sign up to Miguel’s Delaney’s free weekly newsletter Please enter a
valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our
privacy notice Thanks for signing up to the

Football email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

It was the sequel Newcastle United did not want, the second cruel comeback in as many Champions League games. For some 45 minutes, including half-time, they
could savour the sight of a table that showed them in second, permitting them to imagine a date with Real Madrid or Bayern Munich in the knockout stages. And
then, little more than half an hour, they were ejected from Europe altogether.

Christian Pulisic’s equaliser threatened to condemn them to the Europa League.
</item 16>

<item 17>
England choose survival over oblivion and a chance of summer trip to France | Jonathan Liew (The Guardian, 2023-12-01T22:57:40+00:00)
after newsletter promotion

And clarity is perhaps what this team has been lacking most of late: clarity of selection, clarity of formation, clarity of mission and motivation. How much
prestige should we really attach to the Nations League, anyway? Is it primarily an Olympic qualification shootout or something worth winning in its own right?
England ended up trying to answer these questions on the hoof, and somehow it was only when their options had finally clarified down to one – survival or
oblivion – that they recovered their poise and verve.

This entire post-pandemic international cycle – a Euros, a World Cup, an Olympics and another Euros squeezed into three years – feels like a kind of sadism
dressed up as a panorama of opportunity. There is a school of thought out there that a fallow summer might not have been the worst thing for this team: time to
reflect and process, time to breathe, time to refresh.

Instead, they now travel to Glasgow on Tuesday for one last push. The minds are still frazzled.
</item 17>

<item 18>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Detroit Lions: Have they fixed their defense?

What I think: The Lions are 11.3 EPA per game better on defense from last season to this season, the second-largest gain for any team since last season. The
schedule has something to do with that, but the 2022 defense was so bad, it couldn’t stop Carolina. Detroit will win the NFC North and return to the playoffs,
which will make this season successful no matter what happens from there. But we won’t find out until the postseason just how much better the defense might be,
because the remaining schedule features so many weak offenses. That includes Chicago twice, Green Bay, Denver and Las Vegas.

Exec comment: “Yes, I do buy them. This is a league full of teams who do not really know who they are week to week. Detroit knows who they are, and they play to
their identity. Anytime you know who you are and play to that style, you have a chance to be dangerous.”
</item 18>

<item 19>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
6, especially as Ilkay Gundogan enters the twilight of his career. The new boss will also want to raise Kimmich's level of play back to old heights, as the
ever-present Bayern star has seen his level drop in recent years for both club and country but remains a special talent.

Germany criticized for travel schedule vs USA, Mexico

The DFB has taken significant flak from the German press for their travel to North America to play the United States and Mexico.

There's likely some form of superiority complex involved, with those following the German national team surely miffed that a European giant is traveling across
the globe to meet CONCACAF sides with far thinner World Cup resumes. However, a closer look at their travel schedule does invite some questions as to how
they've made use of the international break.

Most notably, the Germany squad will return to Europe just a single day prior to Borussia Dortmund's first match out of the break, which sees BVB play Werder
Bremen on Friday, October 20.
</item 19>

<item 20>
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang (TalkSport,
2023-10-20T21:34:28+00:00)
And they boast a brilliant record against the Blues of late, winning six out of their last seven meetings.

They have triumphed in their last three trips to Stamford Bridge, and haven't lost in a London derby since May 2022.

As for Chelsea, they go into their match against the Gunners hopeful of a result having won their last three games in all competitions.

Both teams face injury doubts, with Arsenal to potentially be without Bukayo Saka and William Saliba, while it remains to be seen if Reece James and Armando
Broja feature for the hosts.

9 Saka missed Arsenal's 1-0 victory over City at the Emirates last time out Credit: Getty

Sheffield United desperate for points against lacklustre Manchester United

With just one point on the board, Sheffield United's season could not be going much worse given they are rock bottom.

With a fixture against Manchester United on the cards, though, they may feel their hopes could be looking up given Erik ten Hag's men disappointing season.
</item 20>

<item 21>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
However, it's also possible he decides to stay on for the 2026 World Cup cycle, particularly if England have a good tournament in Germany. In that instance, he
would only be available for double duty on a temporary basis, and that would simply be too messy to outweigh the benefits. Brazil are currently in that boat,
and it's all gone wrong for Fernando Diniz despite his Copa Libertadores victory with Fluminense.

Mauricio Pochettino

In the event Todd Boehly proves to sport just as itchy a trigger finger as his successor Roman Abramovich at Chelsea, it's possible that Mauricio Pochettino
becomes available should Manchester United look to move on from Erik ten Hag. But would he really be a sellable hire, having just failed in London after bombing
at PSG and departing Tottenham in acrimonious manner? It seems unlikely that United would be interested in someone who demands significant club control and will
have just been fired from a struggling league rival.
</item 21>

<item 22>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
It was already a drab game, with a muted crowd.

It didn’t help that Bruno Fernandes blazed United’s best opportunity over the bar after good work from Aaron Wan Bissaka. It looked like it was going to be one
of those games. It certainly wasn’t one of those big European nights at Old Trafford.

On 71 minutes, Bayern managed what they had been half-heartedly threatening all game. They also did it at near walking pace. Kingsley Coman had weaved his way
through the centre, for the ball to eventually be worked to Harry Kane. The English forward clipped an artful ball back through for Coman who finished
emphatically.

Kingsley Coman’s goal ensured Manchester United were knocked out of Europe (PA)

It was almost too easy for him. Why did Andre Onana stay so close to his line? If that sounds like the set-up for a joke… well, you can write your own
punchline.

This is the current reality for United.
</item 22>

<item 23>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
With the United States set to test themselves against one of Europe's most powerful sides, the opponents are entering a transitional phase as well.

Germany are considered one of the preeminent national team programs in the world, but recent years have humbled Die Mannschaft. They have been eliminated in the
group stage of two straight World Cup tournaments, an unthinkable slip in stature given they had never been bounced from any World Cup that early in history
prior to 2018.

With Hansi Flick unable to steer the team to safer waters in Qatar, Julian Nagelsmann has taken over as new Germany head coach.

At just 36 years old, Nagelsmann is a rising star, having spent three successful seasons at Hoffenheim followed by two years at RB Leipzig, which catapulted him
to the managerial post at Bayern Munich in 2021. He steered the Bavarian giants to the Bundesliga title in his first season, but he was sacked by the club in
March of 2023 amidst a furious league title fight.
</item 23>

<item 24>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
Under the brash Jose Mourinho – an antagonist to his legendary United counterpart Sir Alex Ferguson – Chelsea embarrassed third-placed United in 2004/05,
winning the trophy while finishing 18 points ahead of them and, at one point, forcing Ferguson's players to give them a guard of honour at Old Trafford because
of the timing of their title win.

United closed the gap to finish eight points behind Chelsea in second the following season, then returned to the top in 2006/07, the deposed champions coming
six points short of their total.

Two points separated the teams as United won the Premier League again in 2007/08, and there would be one more changing of the guard to come when Chelsea
finished first above United in 2009/10 – only for United to finish top a year later.

That ultra-tight Champions League final encapsulated how close the rivalry had become in a competitive sense, and both teams have won the Premier League since
then, leaving United on a record 20 titles and Chelsea on six.
</item 24>

<item 25>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
That he can shout down the noise in the short term while building something in the long term. Right now, in the raptured afterglow of a big win, it feels like a
gamble being won. But best to come back and check in a few days, just to make sure.
</item 25>

<item 26>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
Sign up to Miguel Delaney’s Reading the Game newsletter sent straight to your inbox for free Sign up to Miguel’s Delaney’s free weekly newsletter Please enter a
valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our
privacy notice Thanks for signing up to the

Football email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

They sang the name of Erik ten Hag’s predecessor. Not in a gesture of dissent, but as a reminder of a time when Manchester United were Europe’s best and an
evening without which a certain Norwegian would never have become their manager two decades later. After all, who put the ball in the Germans’ net? Ole Gunnar
Solskjaer. But that was a different millennium, a different United. Nostalgia underpinned Solskjaer’s management.
</item 26>

<item 27>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
7 Shakhtar Donetsk 1-0 Barcelona Nov. 7 Porto 2-0 Antwerp Nov. 28 Shakhtar Donetsk 1-0 Antwerp Nov. 28 Barcelona 2-1 Porto Dec. 13 Antwerp 3-2 Barcelona Dec. 13
Porto 5-3 Shakhtar Donetsk

Champions League Round of 16 lineup: Which teams have qualified?

The following teams are qualified for the Champions League Round of 16:

Bayern Munich, Real Madrid, Real Sociedad, Inter Milan, Manchester City, RB Leipzig, Atletico Madrid, Lazio, Borussia Dortmund, Barcelona, Arsenal, PSV, PSG,
Porto, Copenhagen, Napoli

When is the Champions League Round of 16 draw?

The draw for the Round of 16 will be made in Nyon, Switzerland at UEFA's headquarters on Monday, December 18, 2023 at 12 noon CET (6 a.m. ET).
</item 27>

<item 28>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
MORE: Champions League Round of 16 schedule, draw & qualified teams

Champions League permutations, scenarios: What teams needed to qualify

Group A

Team GP W D L GD P Bayern Munich (Q) 6 5 0 0 +6 16 Copenhagen (Q) 6 2 2 2 0 8 Galatasaray 6 1 2 3 -3 5 Manchester United 6 1 1 4 -3 4

Bayern Munich coasted into the knockout rounds but Copenhagen, Galatasaray and Manchester United all entered the final matchweek with a chance of joining the
Bundesliga giants.
</item 28>

<item 29>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
He had taken Miguel Almiron’s pass and teed himself up. His initial non-celebration may have reflected his own surprise at the unerring accuracy of his strike.

Theirs was the right response to the disappointment in Paris, a stirring effort. At this level, Newcastle do not possess a talent advantage but they can seek to
outwork anyone. They rattled Milan by running at them. It took two astonishing interventions to stop them scoring both before and after Joelinton’s strike.

At 0-0, Fikayo Tomori made a magnificent goal-line tackle to stop Miguel Almiron applying the finishing touch to Joelinton’s low cross. It was a remarkable
rescue act but pressure told when the Brazilian struck. Another almost joined him on the scoresheet at 1-1.

Newcastle saw their European dreams slip away (Getty)

Maignan tipped Bruno Guimaraes’ 20-yard shot onto the bar.
</item 29>

<item 30>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
4 Fernandes criticised their lack of ability to kill games off Credit: Getty

He added: "It's too bad to be honest, I don't want to be too negative but for what we've been doing in the Champions League is not enough, we have to control
our games every time.

"It's not the first game we've had like this, even with FC Copenhagen, I understand we had one player less but we scored to make it 3-2 and we had to secure the
result.

"We have to understand in these kind of games, in these kind of stages, you have to be smart enough and manage the game better."

United have also conceded 14 goals in the Champions League group stages, a new and unwanted record for the club that could get worse when they face Bayern in
the final match.
</item 30>

<item 31>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
His latest acrobatic effort is well wide of the goal.

49th minute: Jackson has a glorious chance at the back post to make it 2-1 but he can't keep his header down!

46th minute: Both sides make a change at the break. Sergio Reguilon comes on for Lindelof and much to the delight of the Chelsea fans, Reece James comes on for
Cucurella.

HT: That's all from a hectic first half, hopefully more of it to come in the second!

45th minute: GOAL! 1-1! The former City man finds the bottom corner with a delicate stroke past Onana. It's a wonderful goal from Cole Palmer to pull level
right before the break.

36th minute: And that should be the equaliser! Mudryk finds himself in the box on his weak foot but the Chelsea forward drags his effort wide.

32nd minute: McTominay should have his second!
</item 31>

<item 32>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
The youngster then cut the ball back to Harry Maguire whose effort rebounded perfectly into the path of McTominay. The Scotland international took one touch
before blasting past Sanchez.

United led for the majority of the first 45 minutes but failed to build on their lead and were pegged back by the former Manchester City man, Cole Palmer. The
21-year-old, who made the transfer from the Etihad Stadium to Stamford Bridge in August, stroked the ball into the far corner with deadly accuracy. It was his
fifth Premier League goal of the season and his first from open play.

But United continued to put Chelsea under pressure in the second half and after numerous attempts, McTominay headed powerfully past Sanchez. The Scotsman had
seven shots, his most ever in a league game. Despite a flurry of late attacks driven by Reece James, Ten Hag's team stood strong and held on to see out the
victory.
</item 32>

<item 33>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
Harry Kane, for so long billed as a potential United player, didn’t score but did set it up.

This game showed one reason why he is at Germany’s biggest club rather than England’s. His side are through with ease, among the favourites for the competition
even if they do look lacking in a few areas.

Harry Kane’s assist was another reminder of what could have been for United (PA)

Not that you could judge from this game. It was almost a kickabout for them.

Bayern were still having more of the ball and the attacks. This was another tension for Ten Hag to overcome on the night. United were playing in quite a
controlled way when they were going to eventually have to go for it, but Bayern were still getting through that with relative ease.

It meant the team almost looked like they were in two minds, to go with how thoughts were always going to be in Copenhagen. The news came through shortly before
the hour that Lukas Lerager had scored for the Danish side, although it didn’t really change the atmosphere or the energy.
</item 33>

<item 34>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
This was a win that felt a lot tighter than it really was: United inexplicably hanging on at the end despite enjoying 28 shots and an xG tally of 4.07. For long
periods United played some of their most authentically thrilling football of the season, a doctrine of relentless attack that had Diogo Dalot flying forward
from right-back even as the minutes ticked down.

It was also a game that felt more chaotic than it really was. In fact the slippery, slingy nature of the play was largely by design: United hollowing out their
midfield in order to throw bodies forward, Chelsea hollowing out theirs in order to leave men up for the breakaway. It was a game that hung on United’s
determination to keep allowing Chelsea counterattacks, and Chelsea’s determination to keep messing them up. It was a game, above all, that hung on the curious
main character energy of Scott McTominay.
</item 34>

<item 35>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
29 Arsenal 6-0 Lens Dec. 12 Lens 2-1 Sevilla Dec. 12 PSV 1-1 Arsenal

Group C

Team GP W D L GD P Real Madrid (Q) 6 6 0 0 +9 18 Napoli (Q) 6 3 1 2 1 10 Braga 6 1 1 4 -6 4 Union Berlin 6 0 2 4 -4 2

Real Madrid, the 14-time European champions, completed six-wins out of six with a topsy-turvy 3-2 win away to Union Berlin

MORE: Jude Bellingham's incredible stats for Real Madrid this season

That result ruled the Bundesliga side out of the Europa League, a spot Braga claim as consolation after Napoli snuffed out their slim hopes of second place with
a 2-0 win at the Diego Armando Maradona.

Results

Date Fixture/Result Sept.
</item 35>

<item 36>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
5 Joel and Avram Glazer put the Red Devils up for sale in November 2022 Credit: AFP

5 United supporters are desperate to see the Glazers depart Old Trafford Credit: Twitter

The fact the Glazers will remain in situ has not gone down well with supporters, but this is seen as the first step to Ratcliffe eventually removing the
Americans and taking overall control.

The exact timescale as to when that happens remains vague and how much it will cost Ratcliffe overall could depend on United’s sporting and commercial success
in the coming seasons.

Thursday’s board meeting was pre-arranged and while it is expected that Ratcliffe’s proposal will discussed in detail, sources close to United have indicated to
talkSPORT that it is far from guaranteed it will be put to a vote with several details still to be thrashed out.
</item 36>

<item 37>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
3 Inter Milan 1-0 Benfica Oct. 24 Inter Milan 2-1 RB Salzburg Oct. 24 Benfica 0-1 Real Sociedad Nov. 8 Real Sociedad 3-1 Benfica Nov. 8 RB Salzburg 0-1 Inter
Milan Nov. 29 Benfica 3-3 Inter Milan Nov. 29 Real Sociedad 0-0 RB Salzburg Dec. 12 RB Salzburg 1-3 Benfica Dec. 12 Inter Milan 0-0 Real Sociedad

Group E

Team GP W D L GD P 1. Atletico (Q) 6 4 2 0 +11 14 2. Lazio (Q) 6 3 1 2 0 10 3. Feyenoord 6 2 0 4 -1 6 4.
</item 37>

<item 38>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
As Nick Pope had denied Milan victory in San Siro with a string of saves, Stefano Pioli’s team could testify to the difference brilliant goalkeeping can make.
Now they benefited from it. Newcastle had 17 shots, eight on target, but Maignan was only beaten once. Milan had two shots on target but Dubravka conceded
twice.

The loss of the injured Pope may have proved pivotal. But perhaps seven-time winners, and a side who reached the last four last year, displayed greater knowhow.
Maybe they simply had greater strength in depth on a night when Kieran Trippier and Anthony Gordon were taken off because they seemed exhausted.

Newcastle can nevertheless depart the competition with heads held high. One win and five points seem meagre tallies for their contribution to the competition.
They have proof it can be unforgiving, reasons to return. Their first Champions League campaign for two decades will surely not be their last for another 20
years.
</item 38>

<item 39>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
ET).

The teams will be divided into group winners and second-place finishers, with each runner-up drawn against a group winner. No team can be drawn against anyone
from the same country until at least the quarterfinals. Third-place finishers in each group will drop into the Europa League playoff round.
</item 39>

<item 40>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
The 1990s were a hell of a decade. They still are around here.

'We've lost decisive players': Ten Hag says injuries were key to Champions League exit – video

So much for the good news then. The bad news is that Ten Hag’s United have now compiled arguably the worst performance by any English team in a Champions League
group stage. OK, it’s no Blackburn Rovers. But there are extra marks here for United’s pedigree, for the fact the group really wasn’t much of a group, and for
United managing to finish bottom, shipping 15 goals in the process, more than any other English team ever.

Plus of course there were just so many moments of farce along the way, a six-part saga of chaos, collapse and laughter in the dark. We remember Onana diving out
of the way of the ball in Munich. We remember Onana also diving out of the way of the ball in Istanbul.
</item 40>

<item 41>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
It is 30 years since Manchester United’s most famous trip to Istanbul with Champions League elimination on the line. Galatasaray created an unwelcome hell that
Cerberus would have been proud of and a night of sin ended with Alex Ferguson’s side being dumped out of Europe.

United, realistically, required a win to progress after drawing 3‑3 in the first leg of the second‑round tie at Old Trafford but the atmosphere in Turkey
subdued the visitors and the second leg stuttered to a goalless draw. Eric Cantona was sent off late on for his frustrations with the referee and the home
team’s addiction to timewasting. There was a post-match melee in the tunnel involving the United squad and riot police as the trip ended like it began – with
intimidation. Many of United’s team froze, unable to deal with the ferocious and vociferous atmosphere they faced.

The match on Wednesday is not a knockout game but in truth the scenario is not much different.
</item 41>

<item 42>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Goals from West Ham’s Jarrod Bowen and Mohammed Kudus extended Manchester United’s miserable run in the English Premier League.

Bowen bundled home at the second attempt in the 72nd minute, his 11th league goal this season, and Kudus struck his fourth goal in as many games to settle
matters.

It was another worrying setback for manager Erik ten Hag as United suffered a 13th defeat in 26 games in all competitions.

Facebook Twitter Whatsapp Reddit Email Share

A defensive howler from Manchester United and Mohammed Kudus capitalises! ????



What a finish from the West Ham man, but Kobbie Mainoo won't want to see this one back… ????



Stream LIVE, or on-demand after, here ????
</item 42>

<item 43>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
"I would have tried to create a good atmosphere in Germany before the Euros. That's why I would be in all 10 European Championship stadiums for the friendly
matches and would have shown myself there once as a DFB selection. That can create a mood. But what do we want in the US at this point?"
</item 43>

<item 44>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
TIMELINE OF THE TAKEOVER SAGA

It was in November 2022 as Qatar became the centre of the football universe during the controversial 2022 World Cup that the Glazers revealed they were looking
to cash in all or at least some of their shares.

The bombshell announcement was seen by the majority of Manchester United fans as the beginning of the end of the divisive and destructive regime that began with
a now-outlawed leveraged buyout in 2005 and saddled the club with debts that at one stage soared to as high as £1bn.

Brothers Joel and Avram, the two most hands-on of the six Glazer siblings who have overall control of United, had instructed the New York-based Raine banking
group to handle the bidding process.
</item 44>

<item 45>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Some inside the club believe Murtough will either be moved sideways or follow Arnold through the exit door. Ratcliffe might have signalled his assessment of him
when, during a March tour of the club, he questioned the signing of a 30-year-old Casemiro on a four‑year deal worth about £350,000 a week. Murtough, whose
football department has a transfer veto, and Ten Hag, who has the same, were responsible for the Brazilian’s signing. The word is that Murtough, present when
Ratcliffe raised this, was hardly impressed. Particularly as Nice, the French club owned by Ratcliffe, recruited Aaron Ramsey, Kasper Schmeichel and Ross
Barkley as part of the nine signings in the same summer Casemiro joined United. Schmeichel was 35 and signed a three-year contract in a £1m transfer from
Leicester; Ramsey, then 31, and Barkley, then 28, came on frees and were given one-year deals.
</item 45>

<item 46>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
"We are a long time from the Sir Alex Ferguson era. Erik ten Hag is a top coach from Ajax but they need a top blueprint not only for now but for the next five
years, and work towards that, and sometimes on that journey there are hard moments when you don't get the right results, even though you're doing the right
things.

"You have to know that, over that period, the consistency of the decision-making will yield a good end result. I think we've seen that both Manchester City and
Liverpool, that when you adopt that long-term strategy you can get real consistency and sustainable success.

"I think that's the biggest thing for Manchester United; putting down their identity of what they want to be today, but most crucially what they want to be in
five years' time, and where they want to be, and what they want to look like; from everything from young players, to the style of play, to the whole culture
peace in Manchester United."
</item 46>

<item 47>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
We should do this on a consistent basis.

"We don't take the benefit in the attacking transition moments, we should be because the ability in the team can take benefit from it. We pay attention to it,
we need to grow. Then games will become easier."

So, what do the stats say?

Sky Sports' Sam Blitz:

Ten Hag is indeed right - Manchester United do rank very highly in their pressing stats in the final two-thirds of the pitch.

United are, as he says, "top of the Premier League" in terms of possessions won in the final third and high turnovers. He is slightly wrong in terms of winning
the ball in the middle third of the pitch - with United second behind Everton in that statistical table.

However, there is still work to be done in terms of improving United's pressing. Their passing permitted per defensive actions (PPDA) tally ranks 10th - so,
average - in the league.
</item 47>

<item 48>
Man United vs Fulham: Red Devils determined to get back to winning ways in PL (Insidesport, 2023-11-03T21:58:48+00:00)
Fulham are in a worse situation than the Red Devils. After a mixed set of results with 3 wins, 3 draws, and 4 defeats, they are sitting in 14th position in the
league table. However, they are still unbeaten in their last two games in all competitions. They won their last match by a 3-1 margin against Ipswich Town in
the EFL Cup round of 16. Before that, they drew 1-1 against Brighton in their last Premier League match. However, they will have a tough time holding onto the
streak in this match.

Manchester United Team News

Man United have been fighting a battle to line up their best XI as players fall victim to one injury after another. Casemiro, who got injured during the
international break, got back on the field against Newcastle United in the EFL Cup match. However, he was taken off at half-time with a new hamstring issue. He
will probably remain sidelined for weeks.
</item 48>

<item 49>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
As Manchester United's season continues to slip away, the pressure around Dutch boss Erik ten Hag continues to get more palpable.

The latest slip saw the Red Devils crash out of Europe as they fell 1-0 to Bayern Munich on the final day of Champions League group-stage play, finishing bottom
of their four-team group to leave them eliminated from Europe in their worst performance in the competition since 2005.

On top of that, they set the record for most goals against in a Champions League group stage by an English club, with 15 conceded in their six games. Their
defensive record has collapsed as the season goes on: from a Premier League standpoint, they sit eighth in the English top flight, but their -5 goal
differential is the worst of any club in the top 10.

With Jim Ratcliffe having now completed the formalities around his investment into the club, taking control of 25% of his boyhood club after a year of
negotiations, the pressure will be piled on even more.
</item 49>

<item 50>
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang (TalkSport,
2023-10-20T21:34:28+00:00)
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang

As the Premier League returns with a Saturday packed full of huge matches, talkSPORT gets the action started at Anfield.

But that's not all there is, with a Rugby World Cup semi-final, a London derby and a packed UFC card among the other offerings.

9 Merseyside derbies are never dull and talkSPORT has the first one of the season live Credit: Getty

9 Everton are starting to look much better after a rocky start Credit: Getty

Here, talkSPORT runs through what is an epic day of sport.

Merseyside derby

Liverpool are sitting in a comfortable fourth place in the Premier League table having picked up five wins out of their opening eight games.

The bad news for Jurgen Klopp is that the Reds lost to Tottenham and only managed a draw with Brighton just before the international break.
</item 50>

<item 51>
Carabao Cup fixtures, draws, results, TV channel, and live streams for every round of EFL League Cup 2023/24 (Sporting News, 2023-12-19T22:08:00+00:00)
All matches will took place in the week beginning December 18, 2023.

Date Match Highlights Tues, Dec. 19 Everton 1-1 Fulham

Fulham advance 7-6 on penalties Highlights Tues, Dec. 19 Chelsea 1-1 Newcastle United

Chelsea advance 4-2 on penalties Highlights Tues, Dec. 19 Port Vale 0-3 Middlesbrough Highlights Weds, Dec. 20 Liverpool 5-1 West Ham Highlights

Carabao Cup fourth round results

The fourth round of the competition trimmed the competition down to 16 teams for the next phase.

EFL League Two side Mansfield Town were the lowest-ranked team left in the competition and they were drawn against League One team Port Vale with defending
champions Manchester United eliminated by Newcastle United.

Date Match Highlights Tues, Oct. 31 Mansfield Town (L2) 0-1 Port Vale (L1) Highlights Weds, Nov.
</item 51>

<item 52>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
Bayern Munich struck twice in the second half to come from two goals down and snatch a 2-2 draw at RB Leipzig but the champions dropped to third in the
Bundesliga with their second draw of the season.

Goals from Leroy Sané and Harry Kane cancelled out Leipzig’s first-half lead but the result left Bayern on 14 points, two behind the leaders, Bayer Leverkusen.
Leipzig, who host Manchester City in the Champions League next week, are fifth, a further point behind.

“Two very different halves from our perspective,” the Bayern coach, Thomas Tuchel, said. “In the first we started well but only for the first two minutes and
missed that huge chance.

“We were too slow, made too many mistakes and were not courageous enough. After the break we showed a different mentality. It was a bit wild, with a lot of risk
but it is a positive result, not to lose after being 2-0 down. We showed character.” Bayern travel to Copenhagen in the Champions League next week.
</item 52>

<item 53>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Results

Date Fixture/Result Sept. 20 Sevilla 1-1 Lens Sept. 20 Arsenal 4-0 PSV Oct. 3 Lens 2-1 Arsenal Oct. 3 PSV 2-2 Sevilla Oct. 24 Sevilla 1-2 Arsenal Oct. 24 Lens
1-1 PSV Nov. 8 Arsenal 2-0 Sevilla Nov. 8 PSV 1-0 Lens Nov. 29 Sevilla 2-3 PSV Nov. 29 Arsenal 6-0 Lens Dec. 12 Lens 2-1 Sevilla Dec.
</item 53>

<item 54>
Pochettino looks past James mistake and stakes future on his ‘Chelsea DNA’ (The Guardian, 2023-10-20T21:30:28+00:00)
Arsenal represent an acid test of the progress and the start of a daunting run in the league; after them, Chelsea face Brentford, Tottenham, Manchester City,
Newcastle, Brighton and Manchester United. Pochettino, though, pushed back against the notion that he was seeking a first statement win at the club, something
to ignite his tenure. All he wants are points to drive his team up from 11th in the table.

Pochettino has appeared mired in a selection crisis since his arrival at Chelsea; James only one element of it and he will be without seven others through
injury against Arsenal.

“The moment we have all the squad at a high level and fit, we can say: ‘OK, we are going to Arsenal, Manchester City and we are going to beat you.’ At the
moment, with the circumstances, I don’t think this game is going to be a statement to say: ‘Be careful, Chelsea is coming,’ or something like this.”
</item 54>

<item 55>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
"So I think there's a lot of question marks in the performances and the way they're going about things at the moment but balance for me is one of the key
aspects that they've got to really find.

"We mentioned in commentary, scars from throwing away leads, those are hard to get away, you've got to really manage games and he mentioned that himself Bruno,
you've got to go out managing games correctly.

"They've got to do that not over one or two or three games, they've got to do that over a period of games now so they can erase those scars that they've created
and they'e grown through bad results and throwing away leads, especially in Europe."
</item 55>

<item 56>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
The UEFA Champions League has reached the end of its group stage, with 16 precious places in the first knockout round now claimed.

Manchester City are looking to go back-to-back after their triumph in last season's Champions League, potentially becoming the first English club since
Nottingham Forest in 1980 to successfully defend the trophy.

The likes of Bayern Munich, Real Madrid and Barcelona have also enjoyed strong group-stage campaigns and will surely be in the mix towards the sharp end of the
competition. Atletico Madrid and Real Sociedad will complete the Spanish contingent in the next round.

Manchester United and Newcastle United will play no further part in Europe, though, having been eliminated by finishing bottom of their groups. Paris
Saint-Germain will be in the Round of 16, though.

The Sporting News reviews the group stage ahead of its final match night and examines what teams from each group need to qualify for the Round of 16.
</item 56>

<item 57>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Almost certain to consult Rangnick before any approach from Ratcliffe, Mitchell may be warned off of a club where long-term thinking hasn’t existed.

But, should Ratcliffe get his man, it could signal exactly the change in fortunes he and every supporter has been hoping for at Manchester United.
</item 57>

<item 58>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Jim Ratcliffe’s move to Monaco in 2020 may have been bad news for the British taxpayer, but not for Manchester United fans.

The chemical billionaire looks set to buy a 25 per cent stake in the Premier League giants after fellow bidder, Sheikh Jassim, withdrew his offer.

6 Ratcliffe could still have a big say at United Credit: getty

6 His wisest move could be to land his old neighbour Mitchell

That news hasn’t been too warmly welcomed by United supporters, who would still have to put up with the hugely unpopular Glazer family in control of the club.

It could, though, mean some sort of progress, if the Manchester born Ratcliffe follows through with his vision to revolutionise the club.

Should Ratcliffe come in, talkSPORT understands that he would take charge of footballing matters, something the Glazers have been accused of having little to no
interest in.
</item 58>

<item 59>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
Lopetegui is most known for his time in charge of the Spanish national team, where he succeeded Vincente del Bosque, but he also has big club experience at Real
Madrid.

Lopetegui has also managed in the Premier League, seemingly on an upward trajectory at Wolves before abruptly leaving just days before the current season amidst
tension with the board. And therein lies the issue around Lopetegui: he has left multiple positions in mysterious and awkward circumstances, with his Wolves
exit reminiscent of his departure from the Spanish national team, where he suddenly departed just days before the start of the 2018 World Cup as news of his
discussions with Real Madrid came to light. Between those two incidents, and his failed tenures at Madrid and Sevilla, would he be worth the risk at Old
Trafford?
</item 59>

<item 60>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
There are no natural right-backs on the roster, meaning he will either have to pidgeonhole a center-back (Antonio Rudiger or Niklas Sule) out wide, sacrifice
Josh Kimmich's presence in midfield to move him back, or move Pascal Gross back. None of those are ideal options.

Whether Nagelsmann deploys a 4-2-3-1 or a 3-2-4-1, the tactical approach will likely remain the same.

Getting the best out of young superstar Jamal Musiala will be one of the most important aspects of Nagelsmann's tenure, as Musiala has blossomed into a
world-class talent at Bayern Munich, but the 20-year-old has just one goal in 23 international caps to this point.

Nagelsmann will also look to introduce a few overlooked players, starting with Robert Andrich who could factor into the midfield setup as a traditional No. 6,
especially as Ilkay Gundogan enters the twilight of his career.
</item 60>

<item 61>
Inter Miami friendly matches for 2024 preseason: Lionel Messi to play Newell's Old Boys, China tour cancelled (Sporting News, 2023-11-30T21:41:00+00:00)
With the 2023 MLS season closing earlier than expected for Inter Miami, eliminated from playoff contention, Lionel Messi will have significant time off before
the new campaign begins in February 2024.

With every new season come preseason friendlies, as the players hope to ramp up their match fitness prior to the start of the coming campaign. Players need game
time to build their bodies to the point where they can play full 90-minute matches, especially when they are contesting multiple games a week.

Inter Miami's preseason will be watched with extra observation as Messi draws considerable attention wherever he goes, home or abroad. The Argentina star had
looked like being part of a tour of China, although that's no longer the case, while the prospect of facing a familiar side from home is a tantalising one.

The Sporting News has compiled all the known preseason matches either confirmed or reported prior to the start of Inter Miami's 2024 season.
</item 61>

<item 62>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
Chelsea subs (12): To be confirmed

How to watch Man United vs Chelsea: TV channel, live stream

Here's how to watch this Premier League match across selected areas of the world's major regions:

Region TV Streaming USA — Peacock Canada — Fubo Canada UK — Amazon Prime Video Australia — Optus Sport India Star Sports 3 Asia Jio TV, Hotstar VIP

UK: This match will be available on Amazon Prime TV.

USA: This game is available for streaming via Peacock.

Canada: Every Premier League game this season is live streaming exclusively via Fubo in Canada, with a new FREE five-day trial for new subscribers.

Australia: Fans in Australia can stream every match live and on demand on Optus Sport.

MORE: Watch Premier League matches live with Fubo in USA
</item 62>

<item 63>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
In November, it will have been a year since the deeply unpopular Glazer family left Manchester United fans rejoicing by announcing they were open to offers for
England’s most iconic football club.

Eleven months on and the saga that, at times has resembled an X-Factor style judges houses audition, may finally be coming to an end as British petrochemicals
billionaire Sir Jim Ratcliffe closes in on a partial takeover.

5 Sir Jim Ratcliffe has an offer on the table for 25 per cent stake of Manchester United Credit: AFP

Ratcliffe’s £1.3billion offer for a 25 per stake in the club he has supported since childhood will be high on the agenda when United’s board of directors meet
on Thursday, but how did we get to this point, what happens next and what could the future look like at Old Trafford?
</item 63>

<item 64>
Salah seals emphatic Europa League win for Liverpool against Toulouse (The Guardian, 2023-10-26T21:00:42+00:00)
Jürgen Klopp’s prediction that Liverpool would not “fly” through the Europa League group stage amounts to their only mis-step so far. Qualification for the
knockout phase is already close at hand with the procession continuing against Toulouse.

Klopp could ring the changes before Nottingham Forest’s Premier League visit on Sunday, give a full debut to 19-year-old left-back Luke Chambers, first
Liverpool outings to Calum Scanlon and James McConnell, and still enjoy a fluent, dominant display. It was polished by goals from Diogo Jota, Wataru Endo,
Darwin Núñez, the highly impressive Ryan Gravenberch and Mohamed Salah. Salah’s strike with the final kick of the game was his 43rd European goal for Liverpool
and took him above Thierry Henry as the most prolific goalscorer for an English club in European competition.
</item 64>

<item 65>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
United have now won their past 19 Premier League games at Old Trafford when scoring first, including all 16 under their Dutch manager.

MORE: Every game on Amazon in December and how to watch

Ten Hag: Crisis? What crisis?

The United manager faced a demanding week amid reports indicating disunity within his team and his players did exceptionally well to block out the noise and
focus on footballing matters.

When asked about a potential crisis, he said: “Crisis? Not for us. We keep calm. We know where we have to build. We are going in the right direction. This team
is capable to be successful.”

And United were successful tonight, thanks to McTominay. Ten Hag explained how his midfielder has managed to become more involved in an attacking sense this
season: "He has a very good smell when to arrive and a very good finish.

"It is not a frustration, in the end, we won but we could have made our lives much easier," he said.
</item 65>

<item 66>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
However, names such as Alli, Heung-Min Son, Toby Alderweireld, Eric Dier and Kieran Trippier set the side up for a bright future, before chairman Daniel Levy
got in Mitchell’s way.

Leaving what he called his ‘dream job’ after less than two years, it was reportedly due to Levy’s over-involvement in negotiations and the recruitment process,
something which wasn’t an issue at his next club – Leipzig.

Ralf Rangnick landed Mitchell and more success followed. Signings such as Dani Olmo, Christopher Nkunku and Amadou Haidara again showcased what Mitchell can do
with the shackles off, and again the results followed.

6 Getting Nkunku from PSG was one of Mitchell's biggest coups Credit: Getty

Many of his signings starred in a run to the Champions League semi-finals in 2020, and in 2022 won the club’s first ever trophy with a DFB Pokal.
</item 66>

<item 67>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Old Trafford (and the training ground)

To find an apt shorthand for the lurching ship that is United, end the search at the roof of their stadium where on Manchester’s (many) wet days rain leaks
through. Old Trafford remains a storied venue but as it continues to crumble the tale of disrepair has become a central narrative in its recent history. As
Premier League titles have become scarce (zero in a decade) the tale of neglect of a ground that dates to 1910 is emblematic of the Glazers’ quasi‑absentee
proprietorship. Ratcliffe will invest $300m (£237m) into infrastructure but this is small beer when considering the multibillion-pound facelift or new venue
required. There is also the cramped Carrington base: as on Sir Matt Busby Way, the footprint is large at the training ground but the configuration and
facilities are ageing – badly.
</item 67>

<item 68>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our
Privacy Policy . We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

On another night, perhaps Chelsea score from one of these counterattacks. Perhaps in another game United come up against a better finisher than Nicolas Jackson,
who for all his talent looks like a man playing football in a hall of mirrors. This is the high-wire act that Ten Hag is enacting: a daring gamble that United
will gain more going forward than they lose going back.

That once Lisandro Martínez and Raphaël Varane come back, once he brings the defensive line up 10 yards, once Rasmus Højlund hits some form, once Mason Mount
gets up to speed, lawless abandon will begin to resemble a sustainable attacking blueprint.
</item 68>

<item 69>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Photograph: Michael Regan/Getty Images

Ensuring a working relationship with the Glazers

For paying an overpriced £1.3bn for his 25% Ratcliffe obtains a major element of control but still the Glazers remain majority owners. The 71-year-old oversees
football policy but these do not exist in a vacuum given that the commercial side affects this and vice versa. Ratcliffe accepts Manchester United have an
impressive revenue-based model that makes the club akin to a cash machine but he is not enamoured of how the money generated is invested – primarily in the
squad. What happens then, for example, if Ten Hag wants a new midfield ace, Ratcliffe agrees but the Glazers cite a downturn in income and thus seek to block
the signing?
</item 69>

<item 70>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
As and when it does get as far as a vote, Ratcliffe can be confident it will be ratified seeing as half of the 12-strong board are members of the Glazer family
and in the event of a split vote, Joel and Avram as co-chairmen will have the deciding say.

Even once the final deal is agreed, it is likely to take at least a couple of months for Ratcliffe to pass the Premier League’s owners and directors test, which
has been made more stringent since Portsmouth became the first top-flight side to go into administration in 2010.

5 Ratcliffe, one of Britain's wealthiest men, previously tried to buy Chelsea

WHAT DOES THE FUTURE LOOK LIKE UNDER RATCLIFFE’S INEOS GROUP?

Ratcliffe is demanding an executive role and overall control of day-to-day football matters and plans to appoint his own sporting director, with former
Tottenham and Southampton transfer guru Paul Mitchell one of the main names in the frame.
</item 70>

<item 71>
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang (TalkSport,
2023-10-20T21:34:28+00:00)
They sit tenth in the table having won four and lost as many from their opening eight games.

But their most recent Premier League victory over Brentford may give the Red Devils hope their season is on the up.

Sheffield United vs Manchester United is live on talkSPORT - kick off is at 8:00pm

9 United got a dramatic win over Brentford before the international break Credit: Getty

An England vs South Africa double header

If you've had your football fix for the day, there's also a packed Saturday of rugby and cricket.

It's crunch time for England in the World Cups as they face South Africa in the semi-final of the Rugby World Cup and in the ODI Cricket World Cup.

After England secured victory over Fiji in the quarter-finals, they now look to overcome defending champions South Africa to advance into their second
consecutive Rugby World Cup final.
</item 71>

<item 72>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

“I think that it is important sometimes that you have to go through those moments to realise what it takes. There are elements that happen in a football match
and elements that happen in the buildup to a football match, so you have to experience all those things if you want to be successful.”

The win against Everton on Sunday was defined by two teenagers, Alejandro Garnacho and Kobbie Mainoo.
</item 72>

<item 73>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
Manchester United got themselves back to winning ways thanks to a superb Scott McTominay brace against Chelsea.

The victory remarkably puts them within three points of rivals Manchester City, after the reigning champions were defeated by Aston Villa, and keeps them in
reach of the top four places.

McTominay is now United's top scorer for the season with six goals, one ahead of Bruno Fernandes and Rasmus Hojlund. The Red Devils' captain had a first-half
penalty saved by Robert Sanchez and United's Danish striker was substituted after another Premier League game without a goal, despite making 11 appearances.

Erik ten Hag's side were dominant in the first half and finally pounced on Chelsea's inability to take control in midfield. Mauricio Pochettino's men attempted
to break at pace but Sofyan Amrabat made a vital interception and Fernandes found Alejandro Garnacho out wide.
</item 73>

<item 74>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
Ten Hag has just told MUTV that Chelsea do not "like to defend" and that United must take advantage of that this evening.

45 mins until kickoff: Raheem Sterling has failed to score in any of his 24 matches against Man United. Could tonight be the ex-Liverpool and Man City player's
night?

1 hour until kickoff: Team news is in! The eyebrow-raising decision from Erik ten Hag is that Marcus Rashford starts from the bench. Mauricio Pochettino starts
the former Man City man, Cole Palmer.

1 hour 30 mins until kickoff: Chelsea have won three of their last four Premier League away games but are without a league win at Old Trafford since 2013...

2 hours until kickoff: It's been a relatively busy start to the week off the pitch for Erik ten Hag, it's time to see what happens on it.

"I had to set some standards"
</item 74>

<item 75>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Stream #PLGoalRush LIVE, or on-demand after, here ???? https://t.co/qE2Kd4Kh3N#OptusSport #PL pic.twitter.com/uRXhc07AAo — Optus Sport (@OptusSport) December
23, 2023

Richarlison scored for a third consecutive match against his old club Everton as Ange Postecoglou’s Tottenham ensured they would be in the EPL top four at
Christmas after a hard-fought 2-1 home win.

Sean Dyche’s visitors crucially had a Dominic Calvert-Lewin effort ruled out by VAR in the 51st minute which could have changed the complexion of the match.

Son Heung-min added to Richarlison’s opener and Andre Gomes scored a later consolation for Everton.

Burnley took all three points with a deserved 2-0 victory over hosts Fulham as Rebecca Welch became the first female referee to take charge of an EPL match.
</item 75>

<item 76>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
With United out of Europe, there are questions about Erik ten Hag’s ability to coach the team (AFP via Getty Images)

These are not the sounds we are used to hearing after that Champions League theme. Something does stir when the anthem is played at Old Trafford amid the
lights. Well, for most, that is, except the players.

This is why there are growing questions for Erik ten Hag himself, even if everyone is constantly keen to put it in a wider context.

Manchester United should not be performing like this on what is supposed to be the classic European night at Old Trafford. This just reminded that all they are
going to have for some time are their memories.

It was another utterly forgettable display.

Bayern, already through but perhaps looking to make a point after their own 5-1 defeat to Eintracht Frankfurt, didn’t even need to step it up to win. They were
quite low-intensity themselves, Kingsley Coman’s winning goal coming from the forward almost walking through the middle of their team.
</item 76>

<item 77>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
Ten Hag on misfiring strikers: We need to be better

Please use Chrome browser for a more accessible video player Manchester United boss Erik ten Hag speaks on the improvement he's seen in goalkeeper Andre Onana
and insists he believes Marcus Rashford can get back to scoring goals

United go into Sunday's derby with a slight striker scoring problem. City forward Erling Haaland has scored more Premier League goals this season (9) than
United's five forwards have managed in all competitions (8).

United's top scorer this season is actually defensive midfielder Casemiro with four strikes so far.

Asked if their forwards are to blame for this frontline problem, Ten Hag replied: "Fault? It's co-operation. It has to click.

"We have shown in some games, we have so many in overload positions to the opponents goal and we don't net or don't even hit the target. We should be doing this
better."

It has been a sobering start to the season for Marcus Rashford, who has one goal so far this term for United.
</item 77>

<item 78>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Manchester United’s century old stadium needs an upgrade. Photograph: Greig Cowie/Shutterstock

Communications

The Glazers treat a microphone or TV camera as United fans do Liverpool or Manchester City: as a fierce enemy. No family member has given a press conference or
interview during their 18-year tenure.
</item 78>

<item 79>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
Man United subs (12): To be confirmed

Ben Chilwell remains unavailable for Chelsea and Malo Gusto has been missing with a knee injury, but fellow defender Reece James is available again after
suspension, as is Marc Cucurella.

Romeo Lavia and Christopher Nkunku are likely to still be sidelined and Conor Gallagher is banned after receiving two yellow cards against Brighton. Carney
Chukwuemeka, Trevoh Chalobah and Wesley Fofana are out.

Chelsea lineup (4-3-3, right to left): Sanchez (GK) — Disasi, Silva, Colwill, Cucurella — Sterling, Fernandez, Caicedo — Mudryk, Palmer, Jackson.
</item 79>

<item 80>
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
</item 80>

<item 81>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
In the second half United’s back five was André Onana, Aaron Wan-Bissaka, Jonny Evans, Raphaël Varane and Diogo Dalot, an entirely random collection of players
signed, at various times, by Ten Hag, José Mourinho, Ole Gunnar Solskjær and Alex Ferguson. Presumably Daley Thompson, Michael Portillo and Howard from Take
That were busy.

By the end United had five academy players on the pitch, ages ranged between 17 and 35, in outline evidence of internal good health, in reality another symptom
of a machine that wants to function properly but has for so long been made to judder along at half-speed. Ever feel like you’re starting to slip into the past
tense for good? When VAR happens at Old Trafford there isn’t even a VAR screen to say “VAR Check”. The 1990s were a hell of a decade. They still are around
here.
</item 81>

<item 82>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Feyenoord 6 2 0 4 -1 6 4. Celtic 6 1 1 4 -10 4

Atletico Madrid and Lazio confirmed themselves as the two qualifiers for the Round of 16 before the final matchday. Top spot in Group E was decided by their
showdown in the Spanish capital on December 13, with Atleti winning 2-0. Feyenoord finish third and drop into the Europa League.

Results

Date Fixture/Result Sept. 19 Feyenoord 2-0 Celtic Sept. 19 Lazio 1-1 Atletico Oct. 4 Atletico 3-2 Feyenoord Oct. 4 Celtic 1-2 Lazio Oct. 25 Feyenoord 3-1 Lazio
Oct. 25 Celtic 2-2 Atletico Nov. 7 Atletico 6-0 Celtic Nov.
</item 82>

<item 83>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
Some 19 of those draws have featured goals for both teams. A 1-1 draw in the fixture is the most common exact scoreline in Premier League history, occurring 14
times.

MORE: Is Raphael Varane leaving Man United?

Last 10 matches between Chelsea and Man City

Competition Date Location Result Premier League May. 25, 2023 Old Trafford Man United 4-1 Chelsea Premier League Oct. 22, 2022 Stamford Bridge Chelsea 1-1 Man
United Premier League Apr. 28, 2022 Old Trafford Man United 1-1 Chelsea Premier League Nov. 28, 2021 Stamford Bridge Chelsea 1-1 Man United Premier League Feb.
28, 2021 Stamford Bridge Chelsea 0-0 Man United Premier League Oct. 24, 2020 Old Trafford Man United 0-0 Chelsea FA Cup Jul. 19, 2020 Wembley Stadium Man United
1-3 Chelsea Premier League Feb.
</item 83>

<item 84>
England choose survival over oblivion and a chance of summer trip to France | Jonathan Liew (The Guardian, 2023-12-01T22:57:40+00:00)
These are issues not so much of tactics but cohesion and energy: the timing of runs, the sharpness required not just to anticipate where the ball is going to
be, but actually get there. You can still chase when you’re running on fumes, but to create: this needs an idea and a vision, the clarity of mind to see the
picture before it has materialised.

skip past newsletter promotion Sign up to Moving the Goalposts Free weekly newsletter No topic is too small or too big for us to cover as we deliver a weekly
roundup of the wonderful world of women’s football Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside
parties. For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see
our Privacy Policy . We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply.
</item 84>

<item 85>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
Also, given he is currently in arbitration with the Yankees, it adds to his trade chances. The reason is that the team won’t want to lose the opportunity to
cash in some money from his trade. The decision appears promising as the team seeks a shift, but the data tells a different story. Gleyber Torres’s Exit Becomes
the Talk of the Town as the Yankees Look for a Rebuild The New York Yankees have been in the news since the league stage ended. First, because of the
possibility of a third-party audit, which was later shunted out. Later, the comments from Aaron Judge brought a lot of attention to the workings of the team,
conflicts, and divisions between the core four. Now it’s the assumptions of changes with the idea of cutting down the $300 million budget for the next season.
One name that is making the rounds for an exit is Gleyber Torres.
</item 85>

<item 86>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
"The first is a transition moment, we spoke about quick release and we don't block the middle.

"The second is an unnecessary free-kick but then we have to defend the free-kick better. The third one we are very good and organised but we got run off and we
are in an overload there.

"So, our mistakes can never happen in the Champions League, you get punished for it, so we have to learn from that."

However, Aston Villa legend Gabby Agbonlahor insists Onana needs to take a significant chunk of the blame for United's collapse on Wednesday night.

"I feel sorry for Onana," Agbonlahor told talkSPORT. "There's a clip of him throwing his gloves to the ground after the game. He's angry with himself.

"But those two free-kicks... you can't score those. They're easy saves and he's cost his team.
</item 86>

<item 87>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
"I had to set some standards"



Erik ten Hag claims there was not a good culture among staff and players before he joined Man United 😬pic.twitter.com/DJWe42mDXY — Sky Sports Premier League
(@SkySportsPL) December 5, 2023

Man United vs Chelsea lineups

Midfielder Casemiro and defender Lisandro Martinez remain out for Manchester United, while Christian Eriksen may not return in 2023.

Mason Mount missed United's defeat at Newcastle United on Saturday and Jonny Evans has not played for almost a month because of a thigh issue. Amad Diallo and
Tyrell Malacia have long-term injuries.

Man United lineup (4-2-3-1, right to left): Onana (GK) — Dalot, Maguire, Lindelof, Shaw — Amrabat, McTominay — Antony, Bruno Fernandes, Garnacho — Hojlund.
</item 87>

<item 88>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
Manchester United's domestic form has certainly shown signs of improvement in recent weeks, but that's far from the case in Europe.

Erik ten Hag's side have once again dropped points from a winning position as they drew 3-3 with Galatasaray in the Champions League, a damaging result in their
bid to reach the last 16.

4 United were once again the victims of their own demise Credit: Getty

Goals from Alejandro Garnacho and Bruno Fernandes fired them into a two-goal lead within 18 minutes before Chelsea loanee Hakim Ziyech struck back.

Scott McTominay scored what he thought would have been a crucial third shortly after the break but United failed to hold on.

Another free-kick from Ziyech caught Andre Onana off guard once again and a strong strike from Kerem Akturkoglu levelled the scoring.
</item 88>

<item 89>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
They defeated Honved before needing a late intervention from Cantona to avoid a deficit heading to Istanbul, where they were greeted at the airport by a horde
of Galatasaray supporters providing a wall of noise and the infamous “Welcome to Hell” banner.

“That was our first foray in the Champions League and we were expected to go through,” says the former United defender Gary Pallister, who was injured for the
game and so had to watch proceedings from the stands. “The hostility is something [to learn from] – I never experienced anything like that in the rest of my
career. You look at that and think it can’t get any worse.”

Thirty years on United head to Turkey knowing they have rarely been convincing in the Champions League in recent years. A 3-1 away win against Paris
Saint-Germain in the 2018-19 round of 16 after losing the home leg 2-0 was the last time they won a crunch match.
</item 89>

<item 90>
Carabao Cup fixtures, draws, results, TV channel, and live streams for every round of EFL League Cup 2023/24 (Sporting News, 2023-12-19T22:08:00+00:00)
26 Mansfield Town (L2) 2-2 Peterborough United (L1)

Mansfield advance 3-1 on penalties Highlights Tue, Sept. 26 Port Vale (L1) 2-1 Sutton (L2) Highlights Tue, Sept. 26 Salford City (L2) 0-4 Burnley (PL)
Highlights Tue, Sept. 26 Manchester United (PL) 3-0 Crystal Palace (PL) Highlights Wed, Sep. 27 Aston Villa (PL) 1-2 Everton Highlights Wed, Sep. 27 Blackburn
Rovers (Ch) 5-2 Cardiff City (Ch) Highlights Wed, Sep. 27 Bournemouth 2-0 Stoke City (Ch) Highlights Wed, Sep. 27 Brentford (PL) 0-1 Arsenal (PL) Highlights
Wed, Sep. 27 Chelsea (PL) 1-0 Brighton & Hove Albion Highlights Wed, Sep.
</item 90>

<item 91>
The Soccer Star on the Verge of Breaking an 89-Year-Old Record (The New York Times, 2023-11-17T21:47:19+00:00)
Kane and Ronaldo, two national-team record scorers still operating in 2023 (Burak Akbulut/Anadolu Agency/Getty Images)

Considering how many hat-tricks Haaland scores for Manchester City, it’s not beyond the realms of possibility that he could score six goals during this
international break to move level with Juve, particularly given Norway’s first fixture is a home friendly against the Faroe Islands today (Thursday), before a
European Championship qualifier against Scotland in Glasgow on Sunday. That said, the Faroes’ defence is less leaky than you might expect — only twice in their
last 22 outings have they conceded more than three times in a game.

Advertisement

The wider question is whether we will ever see Haaland at a major tournament.

Despite the presence of him and Arsenal captain Martin Odegaard, Norway have failed to qualify from their Euro 2024 qualification group directly, with Spain and
Scotland already securing the top two spots.
</item 91>

<item 92>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
Imagine what Manchester United could do if Erik ten Hag hadn’t already lost the dressing room. Yes, it’s been another of those weeks at Old Trafford: rancour,
rumour and recrimination, barbs in the press and barbs at the press, defeat at Newcastle followed by this stirring recovery against Chelsea, and the startling
realisation that United are now three points behind Manchester City. It’s still only Thursday, by the way.

Perhaps ultimately this win only buys Ten Hag a few days’ grace, a warm flume of goodwill that lasts only as long as it takes for Dominic Solanke to run through
on goal for Bournemouth on Saturday afternoon. Back in the grip of crisis, back in the now-familiar lexicon of surly unsourced stories about dressing room
discontent. Such is the way of things at football’s most reliable content provider. This beast must always eat.

But block out the noise for just a moment, as of course United cannot, and something interesting is happening here.
</item 92>

<item 93>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
We remember Onana also diving out of the way of the ball in Istanbul. Casemiro’s red card, lost leads in Manchester, Marcus Rashford unfairly convicted of a
venomous stamp in Copenhagen, when frankly, he’s just not that kind of semi-interested footballer.

And yet with both group games blank at half-time United were still just one goal away here from going through to the last 16, which really would have made for
an excellent punchline. It wasn’t to be. For all their own flaws Bayern are basically a good version of whatever it is United are attempting to piece together.
Kimmich‑Goretzka‑Musiala is an A grade version of Amrabat‑McTominay‑Fernandes. Manuel Neuer is the thing Onana is trying so earnestly to be. Bayern actually did
go ahead and sign Harry Kane.

Harry Kane (centre) and his Bayern Munich teammates applaud fans after their Champions League victory at Old Trafford.
</item 93>

<item 94>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Results

Date Fixture/Result Sept. 20 Real Madrid 1-0 Union Berlin Sept. 20 Braga 1-2 Napoli Oct. 3 Union Berlin 2-3 Braga Oct. 3 Napoli 2-3 Real Madrid Oct. 24 Braga
1-2 Real Madrid Oct. 24 Union Berlin 0-1 Napoli Nov. 8 Napoli 1-1 Union Berlin Nov. 8 Real Madrid 3-0 Braga Nov. 29 Real Madrid 4-2 Napoli Nov. 29 Braga 1-1
Union Berlin Dec. 12 Napoli 2-0 Braga Dec. 12 Union Berlin 2-3 Real Madrid

Group D

Team GP W D L GD P 1. Real Sociedad (Q) 6 3 3 0 +5 12 2. Inter Milan (Q) 6 3 3 0 +3 12 3.
</item 94>

<item 95>
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang (TalkSport,
2023-10-20T21:34:28+00:00)
But Crystal Palace proved to be an unbeatable obstacle for Newcastle last season.

They recorded a goalless draw against Palace in all three of their meetings last season in all competitions.

Newcastle are without Joe Willock and Harvey Barnes through injury - but Sandro Tonali is available, despite allegations of illegal betting which led to him
being sent home from Italy's national team squad.

Meanwhile, Palace have been defensively impressive this term, keeping four clean sheets.

They sit ninth in the table, just one place behind Newcastle, and can vault the Magpies with a win.

Newcastle take on Crystal Palace live on talkSPORT 2 at 3pm on October 21

9 Tonali will be available for the Magpies despite fears he could be banned Credit: Getty

Arsenal looking to remain 'Kings of London' away at Chelsea

Mikel Arteta's side go into the 5.30pm London derby clash full of confidence having beaten Manchester City in their last match.
</item 95>

<item 96>
Man United vs Fulham: Red Devils determined to get back to winning ways in PL (Insidesport, 2023-11-03T21:58:48+00:00)
Fulham Team News

Fulham’s injury situation has not improved so far. Adama Traore is suffering from a thigh problem, Issa Diop is nursing a foot issue, Kenny Tete is out due to
an unspecified injury, and Tosin Adarabioyo is suffering from a groin injury.

However, Tete, Adarabioyo, and Traore are on their way to being fully fit. They could at least make the squad for this weekend’s high-stake match against Man
United. Yet, the coach’s biggest concern revolves around his No. 9 position. With his first goal in the EFL Cup match, Rodrigo Muniz proved that he can be a
good pick for the role on a regular basis.

The coach hinted that he could choose Muniz over Raul Jimenez who is yet to score since he joined Fulham this summer.
</item 96>

<item 97>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
The specifics of how that will work without Hayes’ involvement remain a mystery. It would be understandable for players to feel like they are still auditioning
for an absent director until May rolls around, while still knowing they must perform at the USWNT standard.

Along these same lines, there is at least the suggestion that the federation could be willing to sacrifice coherent preparation for this upcoming Olympic
tournament to focus more on the longer-term project of the 2027 World Cup. That itself represents a marked change from the expectations and pressure of constant
performance and winning that the team is known for.

Is that a good or a bad thing? Perhaps a little bit of both. The USWNT shouldn’t be ruled out of contention for the Olympics by any stretch, but this past
summer’s World Cup did reveal that the problems facing the team are far more foundational than just poor coaching decisions or the strange midfield chemistry.
Balancing realism with the pressure to win feels like a much more sustainable path forward for the USWNT.
</item 97>

<item 98>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
If you already have the Guardian app, make sure you’re on the most recent version.

In the Guardian app, tap the Menu button at the bottom right, then go to Settings (the gear icon), then Notifications.

Turn on sport notifications. Was this helpful? Thank you for your feedback.

“After the break, we were more compact and certainly more energetic, hungrier and more determined,” Milan’s coach, Stefano Pioli, told DAZN. “That is a great
sign when playing every three days and it was a fully deserved victory.”

Milan suffered a potential injury blow as the midfielder Ruben Loftus-Cheek limped off in the first half. “It would be a shame if we lost Ruben, he felt a
twinge near the groin area,” Pioli said. “Unfortunately, injuries tend to come when players are in good shape.”
</item 98>

<item 99>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
And critically, Microsoft has a habit of making its big blockbuster games available to play on Game Pass, for a monthly fee, on the first day they release.

Image source, EPA-EFE Image caption, Bethesda, which is owned by Microsoft, launched its new game Starfield in 2023 - but only on Xbox and PC

It's up to gamers to decide for themselves whether it's a better deal to buy the game or pay to access it.

But it is worth noting this concerned the UK regulator so much it made sure Activision Blizzard games couldn't be streamed exclusively on Xbox for 15 years.

That might be because Microsoft has form here - when the hotly anticipated Starfield came out in September 2023 to critical acclaim, it was available
exclusively on PC and Xbox, and playable on Game Pass from day one.

If games are still on PlayStation, what's in it for Microsoft?

Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.
</item 99>

<item 100>
Man United vs Fulham: Red Devils determined to get back to winning ways in PL (Insidesport, 2023-11-03T21:58:48+00:00)
He will probably remain sidelined for weeks.

Other than Casemiro, Tyrell Malacia and Amad Diallo are suffering from knee issues, Lisandro Martinez is nursing a foot injury, Jadon Sancho is out due to
disciplinary issues, and Luke Shaw is yet to recover from a muscle problem. Adding to that, Victor Lindelof is suffering from a bug that could see him miss this
weekend’s match.

On the other hand, Raphael Varane who missed last day’s match due to an illness of his own, could be back in this match. Aaron Wan-Bissaka was also able to
participate in the last match coming on as a substitute. Hence, he should be able to make a comeback. Marcus Rashford, Rasmus Hojlund, and Bruno Fernandes all
could see themselves in the starting lineup.

Fulham Team News

Fulham’s injury situation has not improved so far.
</item 100>

<item 101>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
Erik ten Hag has disagreed with Jamie Carragher's comments that Manchester United are going backwards this season - by saying the statistics show that his team
has actually improved.

United host local rivals Manchester City in a Super Sunday derby this weekend, live on Sky Sports with kick-off at 3.30pm, in the latest acid test to see how
far Ten Hag's side have improved from last season.

In his column in The Daily Telegraph, Carragher said United's summer signings have led to the club becoming "stale" - and that Ten Hag should now be questioned
about whether he can get the best out of his squad.

But in his pre-match press conference for the City game, Ten Hag hit back at those claims.

"In possession we have to do better, but there are reasons and I don't go into them, but everyone is seeing why. But there are also facts so I disagree [with
Carragher], we are much better," said Ten Hag.

"In high ball regains, we are a top of the Premier League.
</item 101>

<item 102>
Man United vs Fulham: Red Devils determined to get back to winning ways in PL (Insidesport, 2023-11-03T21:58:48+00:00)
Manchester United are yet to recover from their large number of long-term injuries.

Man United vs Fulham Live: Premier League LIVE – MUN vs FUL LIVE – Manchester United are travelling to Greater London for their 11th Premier League match of the
season. Fulham will host the Red Devils in the hopes of finally winning against them for the first time since 2019. It doesn’t seem like they will get a better
chance considering Man United’s horrible run of form. However, the Red Devils came away as winners in both of their last games on road. Hence, the job will not
be easy for Fulham.

Also Read

Manchester United will have to look for a way to get back to winning after 2 major defeats. They were on a 3-match winning run in all competitions when they
faced Man City in their last Premier League match. There was little hope of winning that match considering their form. The fears came true and they lost 3-0 in
the Manchester derby.
</item 102>

<item 103>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
The performance this season was so bad that they find themselves out of Europe altogether as the bottom team in the group, although some at the club might find
solace from that. There wasn’t much else. The second place they aimed for has instead gone to Copenhagen, a club with a fraction of United’s budget. That is
where the damage was done.

While that meant there was only ever a slim hope of going through – and the Danish side’s victory over Galatasaray ensured any win would be irrelevant – the
club’s rich legacy in this competition was built on such defiance. There was absolutely none of it here.

There was nothing much at all. Where was the energy? Where was the intensity? The Stretford End eventually implored United to “attack attack attack” but the
complete absence of any such impulses eventually left some of the stadium booing the side off at the end.
</item 103>

<item 104>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
It shows that while Ten Hag's side do win the ball high up the pitch, opponents do tend to keep the ball as well as play it around United's pressing forwards as
well.

What is PPDA? PPDA is the number of opposition passes allowed outside of the pressing team's own defensive third, divided by the number of defensive actions by
the pressing team outside of their own defensive third. A lower figure indicates a higher level of pressing, while a higher figure indicates a lower level of
pressing.

The other pressing concern United have, which Ten Hag did reference in Friday's press conference, is finishing chances when they win the ball high up.

United have the fourth-highest amounts of shots after winning the ball in their final third, but the glaring statistic is no goals from 104 high turnovers.

As expected, Manchester City have the highest amount of build-up attacks in the Premier League this season, so if United do win the ball high up in Sunday's
derby, they need to start taking those chances.
</item 104>

<item 105>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
after newsletter promotion

This is what Ten Hag has overseen in recent weeks as the protracted sale of the club has entered a new phase, with Sir Jim Ratcliffe’s bid to buy 25% for an
inflated £1.3bn in return for control of football policy expected to go through imminently. But despite any implications this may have for the futures of Ten
Hag’s players, the manager himself does not think the matter is a distraction.

Bruno Fernandes volleys home for Manchester United against Burnley – one of two goals he has scored for the club this season. Photograph: Matthew
Peters/Manchester United/Getty Images

“Of course, they are committed to the club but especially they are committed to this team,” Ten Hag says. “They want to be successful and are therefore aware
you need [to focus on] the team, your teammates. That is how the players are thinking and they are not thinking about strategic reviews or structures or
whatever.”

On Sunday at 3.30pm we will find out just how focused United’s players are.
</item 105>

<item 106>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
Onana has been criticised for his role in Galatasaray's second goal as he allowed Ziyech's shot to spill under him and into the net, although Erik ten Hag says
collectively the defence isn't up to scratch.

"We're winning and then we're losing, we should have taken three points," the United boss told TNT Sports. "But there's also in more games, at home against
Galatasaray, away in Copenhagen, we play so good so I have to make a big compliment to the team.

"But also in the same moment I have to criticise the team and us as coaching staff, me as a manager. We aren't defending good enough, we are leading 3-1 and we
can't afford such mistakes because that makes the difference."

4 Onana had another disappointing performance in goal for United Credit: Getty

"Every goal has it's own story," he added.
</item 106>

<item 107>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
But Ten Hag says he has full faith that the England forward, who scored 30 goals last season, can find his scoring boots again.

"If you give him the trust and I play him every game, most games also he finishes the game. I have strong belief he will return to scoring a lot of goals," said
Ten Hag.

"It also has to do with the co-operation, with the movement around and the distribution to him. We have to work on that and that's my focus point."
</item 107>

<item 108>
England choose survival over oblivion and a chance of summer trip to France | Jonathan Liew (The Guardian, 2023-12-01T22:57:40+00:00)
They’ll always have Paris. Throughout this Nations League campaign this has been an England team fighting its own sense of entropy, still giving everything,
still trying the same plans and processes in the hope that eventually something would click. And at 9.34pm on a briskly cold Wembley night, it finally did. Ella
Toone’s injury-time goal earned England three points and kept their faintly glowing Olympic dream alive. But somehow it also did so much more.

It breathed life into a team and a cycle, and a moment that for so much of the evening had felt like it was drawing to its natural conclusion provided a rousing
encore to a cast preparing for its final curtain. There will be new challenges and new frontiers to conquer soon enough, a fresh set of European Championship
qualifiers in the spring, but for now this iteration of the Lionesses still has tricks up its sleeve, still has talent and creativity to burn, still has a fire
that can scorch any team on the planet.
</item 108>

<item 109>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Porto (Q) 6 3 0 2 +7 12 3. Shakhtar Donetsk 6 3 0 3 -2 9 4. Antwerp 6 1 0 5 -11 3

Barcelona's 2-1 home win over Porto sealed their place in the Round of 16 from Group H. They are joined by the Portuguese side, who beat Shakhtar Donetsk 5-3 in
a matchday-six thriller. Shakhtar take the Europa League spot.

Results

Date Fixture/Result Sept. 19 Barcelona 5-0 Antwerp Sept. 19 Shakhtar Donetsk 1-3 Porto Oct. 4 Antwerp 2-3 Shakhtar Donetsk Oct. 4 Porto 0-1 Barcelona Oct. 25
Barcelona 2-1 Shakhtar Donetsk Oct. 25 Antwerp 1-4 Porto Nov. 7 Shakhtar Donetsk 1-0 Barcelona Nov.
</item 109>

<item 110>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
7 Atletico 6-0 Celtic Nov. 7 Lazio 1-0 Feyenoord Nov. 28 Lazio 2-0 Celtic Nov. 28 Feyenoord 1-3 Atletico Dec. 13 Atletico 2-0 Lazio Dec. 13 Celtic 2-1 Feyenoord

Group F

Team GP W D L GD P 1. Bor. Dortmund (Q) 6 3 2 1 +3 11 2. PSG (Q) 6 2 2 2 +1 8 3. AC Milan 6 2 2 2 -3 8 4. Newcastle 6 1 2 3 -1 5

Group F confirmed one qualifier ahead of the final round of matches with the impressive Borussia Dortmund sealing their place in the Round of 16.
</item 110>

<item 111>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
Which, as the German champions have not lost in 40 group-stage games in this competition and United have not beaten anyone resembling a top team this season,
always felt unlikely.

This was far from their worst performance of the season, nowhere near as bad as Bournemouth or Crystal Palace or Newcastle, or the other defeat to Newcastle.
They were not as self-destructive as they had been in Denmark and Turkey and at home to Galatasaray. But they still lost.

Harry Maguire’s injury forced him off the pitch as 36-year-old Jonny Evans replaced him (EPA)

And they still went out, with four points, in fourth place. Go back a couple of months and Raphael Varane had said United could win the Champions League. On a
night when Ten Hag seemed to revise his opinion of the quadruple Champions League winner, the defender may need a rethink. Instead, United won a lone game in it
and even that required a penalty save to deny FC Copenhagen a draw.
</item 111>

<item 112>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
In either setup, the forward line will shift horizontally to allow a midfield player to drive into space, and given options once halted to either play into the
crowded forward line or release a bombing full-back to the off side, both of which can stretch or confuse an opponent's defensive unit.

Having spent time in the Red Bull system, Nagelsmann also deploys a complicated press that, like Gregg Berhalter, starts with the lone central striker. The goal
is to force the opponent to play the ball into overload traps out wide, or if the opponent plays centrally, a defensive midfielder would step up at the base of
a diamond (with two midfielders on the sides and the striker at the top) which would overwhelm an opposition midfield trio.

How will Germany play under Julian Nagelsmann?

The question, now, is how all this will translate to the German national team.

Looking at Julian Nagelsmann's first squad of 26 players, the biggest question is which formation he will play.
</item 112>

<item 113>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
Garnacho scored with an incredible overhead kick and Mainoo impressed on what was his full Premier League debut, which could earn him a start in Turkey and an
education in European football.

Around them are players who have succeeded on hostile nights. But if they thought Goodison Park was unwelcoming, they will be in for a surprise on Wednesday and
will need to find communal coping mechanisms. Fail to do so and they will just have to live and learn for next time.
</item 113>

<item 114>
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
</item 114>

<item 115>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
“I think it was a decent 72 minutes where we didn’t take our chances. We should’ve gone in the lead but we didn’t and then it was one moment of switching off,”
he said.

“At this moment we are not top, but we have seen last week against the top of this league we were head-to-head. We didn’t score, we had the best opportunities
of the game.

“There we defended very well for 90 minutes, that has to be always our standard like what we did there. You have to bring that to every game on the pitch.”

Liverpool and Arsenal played out a thrilling 1-1 draw at Anfield that ensures the London side will top the English Premier League on Christmas Day.

Gabriel gives Arsenal a three and a half minute lead at Liverpool! ????



This top-of-the-table clash explodes into life early – and that's the Gunners' fastest ever goal at Anfield in #PL history! ⚡️
</item 115>

<item 116>
8 predictions for AI in 2024 (TechCrunch, 2023-12-19T16:19:34+00:00)
But 2024 will be the year something gives. Where exactly it is impossible to predict, as research is active at the frontiers of this field.

The seemingly magical “emergent” capabilities of LLMs will be better studied and understood in 2024, and things like their inability to multiply large numbers
will make more sense.

In parallel, we will begin to see diminishing returns on parameter counts, to the point where training a 500-billion-parameter model may technically produce
better results, but the compute required to do so could provably be deployed more effectively. A single monolithic model is unwieldy and expensive, while a
mixture of experts — a collection of smaller, more specific models and likely multimodal ones — may prove almost as effective while being much easier to update
piecemeal.

Marketing meets reality

The simple fact is that the hype built up in 2023 is going to be very hard for companies to follow through on.
</item 116>

<item 117>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
It is a global context." Does he still feel the same way?

Graham Potter

While Potter's time at Chelsea crashed and burned, many still rate the former Brighton & Hove Albion boss highly and he could be in line for a project job such
as this. Indeed, there have previously been rumours that Sir Jim Ratcliffe, the INEOS founder on the brink of purchasing a 25 per cent stake in United, would
like Potter at the club. He has been out of work since his Blues tenure came to a close back in April, but it would be a hard sell to fans after his time with
the London club went so poorly.

Roberto De Zerbi

One of the fastest rising managers in the game, Brighton manager Roberto De Zerbi is known for his tactical innovation in transitional play, and his name has
cropped up a number of times when big clubs have an opening.
</item 117>

<item 118>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
Say what you will about the adults who were involved in the in-person scouting scandal. Staffer Conor Stallions and assistant coach Chris Partridge are gone.
Harbaugh was suspended. He addressed the team Friday, and McCarthy listened closely.

"The one thing he said that stuck out, the whole mantra, 'The Team, The Team, The Team,'" McCarthy said. "He said we are that team."

That is true. This is the most mature player-led Michigan football team on the field since 1997 – when the program beat Ohio State 20-14 in a top-five showdown
and split the national championship with Nebraska.

Since then, the Buckeyes found a way in these high-magnitude games, with 2006 and 2016 the best examples. On a stage that was somewhere in between those
classics, the Wolverines pointed the pressure in the other direction. Marvin Harrison Jr.
</item 118>

<item 119>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
19 Young Boys 1-3 RB Leipzig Sept. 19 Man City 3-1 Red Star Belgrade Oct. 4 RB Leipzig 1-3 Man City Oct. 4 Red Star Belgrade 2-2 Young Boys Oct. 25 RB Leipzig
3-1 Red Star Belgrade Oct. 25 Young Boys 1-3 Man City Nov. 7 Man City 3-0 Young Boys Nov. 7 Red Star Belgrade 1-2 RB Leipzig Nov. 28 Man City 3-2 RB Leipzig
Nov. 28 Young Boys 2-0 Red Star Belgrade Dec. 13 RB Leipzig 2-1 Young Boys Dec. 13 Red Star Belgrade 2-3 Man City

Group H

Team GP W D L GD P 1. Barcelona (Q) 6 4 0 2 +6 12 2.
</item 119>

<item 120>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
“Certain things [here] are different,” shrugs Ten Hag when asked why the No 1 is taking time to settle in England. “OK it is 11-v-11, and it is about attacking,
defending, transition. But there is more: the approach to the game, the speed of the game, the intensity. The varieties in styles. So there is absolutely a
difference and players need to adjust, need time to do so.”

Last season’s derby at Old Trafford ended in a 2-1 win for United. Bruno Fernandes’s equaliser was controversial with Marcus Rashford offside but not so the
goal was chalked off as he had not touched the ball. So far this term the captain has scored two goals in 12 United appearances and Ten Hag has no doubt he can
be a major factor in Sunday’s showdown.

“If he does [score] again, I’ll be happy,” the manager says. “Bruno is an [effective] player when we have a lot of the ball.
</item 120>

<item 121>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
"We started very good, proactive, brave, we created a lot of chances in that moment, we could have gone up with two or three goals."

Man United vs Chelsea final score

Final score Goalscorers Man United 2 McTominay 19', 70' Chelsea 1 Palmer 45'

Man United vs Chelsea live updates, highlights from Premier League

FT: United can breathe a sigh of relief and hold onto a crucial three points!

90th minute: Broja hits the post! That was so close to the equaliser for Chelsea. There are four minutes of added time.

80th minute: Garnacho so nearly makes it 3-1 to United but his delicately finish toys with the goalline.

74th minute: An insane recovery run and block by Reece James denies Garnacho from doubling United's lead. He was picked out superbly by Onana to kickstart a
rapid counter by the hosts.

70th minute: GOAL! 2-1 United!
</item 121>

<item 122>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
Antonio Conte

Former Chelsea and Tottenham boss Conte hasn't cropped up near the top of any betting lists, but there could be some sense in hiring the Italian to take over at
Old Trafford. Conte has been out of work since his acrimonious departure from Tottenham this past summer, after he seemingly shoved his way out of the club
amidst reports he was utterly miserable in London.

While the idea of a control freak such as Conte taking over the Manchester United mess could easily be a recipe for disaster, the club could also seek out a
fixer of his nature, hoping for an immediate boost they can build on once things crumble under the Italian, as they often do. Still, the Red Devils would likely
have competition as he seems to prefer working in his home country.

Julen Lopetegui

Fifty-seven-year-old Spanish boss Lopetegui represents maybe the perfect mix of experience, availability, and interest as Manchester United seek out possible
new managers.
</item 122>

<item 123>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
They're easy saves and he's cost his team.

"If Onana doesn't make those two mistakes, I think United go on to win 4-1.

"He's so laid back on the ball that he can't switch on, he's late to dive for the free-kicks."

4 United now face a huge task in their hope of reaching the last 16 Credit: AFP

United's 12 goals in the group stage is the fifth highest tally out of any club but their defensive woes have been their downfall, and former defender Rio
Ferdinand cites a lack of balance as to why.

The 2007/08 Champions League winner with Man United said: "I think they've got to look at themselves.

"You can't go into a Champions League campaign and score nine goals in three away games and have one point at the end of it. I think that shows you that there's
a lack of balance in the team at the moment.
</item 123>

<item 124>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
But he also pops up in the channels, on the wing, either supporting the man in possession or offering himself for the quick switch of play.

Great times for a great guy. But, of course, if you commit a midfielder to this role, then you leave gaps elsewhere. One of the reasons Chelsea found it so easy
to play through United was that, with the forwards pushed high and McTominay as the secret sauce in the final third, there were open spaces every time they
played through the press. Chelsea’s goal was a case in point: two simple vertical passes straight through the centre via Mykhailo Mudryk to Cole Palmer, passes
that McTominay could see coming but could do precious little to stop.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties.
</item 124>

<item 125>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
Manchester United managers since Sir Alex Ferguson

If Manchester United were to appoint a new manager, that person would be the ninth coach to take charge of a United team following Sir Alex Ferguson's
retirement in May 2013, including caretaker/interim managers Ryan Giggs, Ralf Rangnick and Carrick.

Manager Honours Games David Moyes Community Shield 51 Ryan Giggs (caretaker) — 4 Louis van Gaal FA Cup 103 Jose Mourinho Community Shield, Europa League, League
Cup 144 Ole Gunnar Solskjaer — 168 Michael Carrick (caretaker) — 3 Ralf Rangnick (interim) — 29 Erik ten Hag League Cup *

*Still manager of the club
</item 125>

<item 126>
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
</item 126>

<item 127>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
Varane was summoned from his inexplicable exile, after a 10-game absence when both Luke Shaw and Jonny Evans were preferred at centre-back to a World Cup
winner. He performed with an assurance to make his omission all the odder, but it has scarcely been the only U-turn in selection; with Harry Maguire and Scott
McTominay, Ten Hag is compiling a group who were first out of his plans and then back in. For a manager who likes to project an image of strong, decisiveness
leadership, he has had to reverse course rather too often. But then his team are going backwards.

When Coman scored, United became the first Premier League side to concede 15 goals in a Champions League group stage. When Maguire hobbled off, holding his
groin, and Evans came on, United had a man who played in United’s 2007-08 Champions League-winning campaign, dragooned into service 16 years later.
</item 127>

<item 128>
Top goalscorers of 2023: Cristiano Ronaldo brings up 50 goals with Erling Haaland and Harry Kane also high on list (TalkSport, 2023-12-12T22:36:24+00:00)
8 Kane already has 25 goals for Bayern in all competitions Credit: Getty

1. Cristiano Ronaldo (Al Nassr/Portugal) - 53 goals

Ronaldo has chipped in with 43 goals for Al Nassr to prove he never left his shooting boots back in Europe.

He has even banged in ten times for Portugal, as he helped the Euro 2016 winners triumph in all ten of their Euro 2024 qualifying matches.

His half-century in 2023 is the eighth time in his career that he has scored at least 50 goals in a calendar year.

His two strikes in the 5-2 win against Karim Benzema's Al Ittihad saw him leapfrog above Kane and Mbappe.

And with Al Nassr still having one match left before 2024, he could add to his ever-growing tally.
</item 128>

<item 129>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
No family member has given a press conference or interview during their 18-year tenure. Ratcliffe has arrived on a ticket of, partly, being the local lad made
good (Failsworth, where he was born, is next to Newton Heath, United’s birthplace) so if he proves as silent as the Americans then this will be: a) poor PR; and
b) just plain poor. Football fans can be classed as the most loyal citizens of any society but even the faith of United enthusiasts has been stretched by the
cold relationship created by the Glazers’ stance regarding communication. A tap-in, then, for Ratcliffe is to remedy this by opening and maintaining a regular
line into supporters.

The Glazer family have little relationship with the Manchester United fans – something Ratcliffe would do well to avoid.
</item 129>

<item 130>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
Arguably the most memorable game between the pair is the 2008 UEFA Champions League final, when United goalkeeper Edwin van der Sar saved Nicholas Anelka's
penalty to give his side victory following a 1-1 draw after extra time.

Man United vs Chelsea all-time results (all competitions)

Games Man United

wins Chelsea

wins Draws 193 82 55 56

Man United vs Chelsea recent results

Ahead of their visit to Old Trafford in December 2023, Chelsea’s most recent Premier League away win against Manchester United was a 1-0 win in May 2013.

At that point, they had won more Premier League games at Old Trafford (six) than any other side, but they proceeded to draw six and lose four of their next 10
trips to M16.

Manchester United are currently 11 Premier League games unbeaten against Chelsea since November 2017. However, the fact that seven of those matches ended all
square has helped to make the game the most drawn fixture in Premier League history.
</item 130>

<item 131>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
They will always have the past at Old Trafford, but Evans may be consigned to it; perhaps, in time, Ten Hag, too.
</item 131>

<item 132>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
"In high ball regains, we are a top of the Premier League. In the middle [of the pitch] ball regains, we are top. The pressing is very good. So that's not the
truth, what he [Carragher] is telling."

Please use Chrome browser for a more accessible video player FREE TO WATCH: Highlights from Sheffield United’s Premier League clash with Manchester United

In a fortnight where United have picked up three straight wins against Brentford, Sheffield United and FC Copenhagen, albeit via far from convincing
performances, Christian Eriksen said United still need to find their "balance and routines" this season.

Asked about those comments, Ten Hag said: "We are in the right direction. We have a way to go. I see positives but I see negatives.

"What Christian is referring to is we are not consistently in possession on the level where we can be. Like Arsenal away, the first 30 minutes in Bayern Munich
away. We should do this on a consistent basis.
</item 132>

<item 133>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
The 42-year-old has also led the Red Devils before on a caretaker basis, installed back in 2021 after Ole Gunnar Solskjaer's dismissal and leading the club to
some big wins over Arsenal in league play and Villarreal in the Champions League before Ralf Rangnick took over.

Hansi Flick

The former German national-team manager only lasted two years on the job with Die Mannschaft, before their failures at the 2022 World Cup caught up with him.
Yet Flick has big club experience, having led Bayern Munich first as an assistant under Niko Kovac and then for two years as manager, winning the treble in
2019/20 en route to being named UEFA Coach of the Year.

Yet Flick's lack of experience of any kind outside Germany — he has just one year abroad, as an assistant at Red Bull Salzburg — coupled with his struggles at
the national-team level could give some pause at bringing him to England for such a project position.
</item 133>

<item 134>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
All three players left Nice this summer. Newcastle’s sporting director, Dan Ashworth, and Paul Mitchell, Monaco’s sporting director until March, are among those
mentioned in dispatches as a potential Murtough replacement.

Can any CEO make United a best-in-class elite club again?

Blanc, who has an MBA from Harvard, is billed as the “Lionel Messi of business” by Nice’s chief executive, Fabrice Bocquet. At 60 years old Blanc has been the
Juventus CEO and president, CEO at Paris Saint‑Germain and French Tennis, and the executive overseeing the Tour de France. But once he or whoever becomes
Arnold’s successor is in place, it will dawn rapidly that United are a one-off hydra-headed beast of a club which is treacherously difficult to control. And
there is this, too: across town Manchester City have accrued six championships since United’s last in 2013 and boast a commercial operation that leaves
Ratcliffe’s new concern light years behind.
</item 134>

<item 135>
Everton players and fans will be fired up by points penalty, asserts Sean Dyche (The Guardian, 2023-11-24T22:30:32+00:00)
I think they can sense it again. That’s what I think. I think they sense we are getting back to an earthiness, a determined Everton group of players who will
really have a go.”

Dyche declined to comment on the implications of Everton’s punishment for Manchester City, who have been charged with 115 financial breaches by the Premier
League, and deny any wrongdoing, and Chelsea, who are also under investigation by the football authorities.
</item 135>

<item 136>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
United fans will no doubt note the rich irony in the fact that these days McTominay is basically doing the job they once paid Paul Pogba to do. Marauding
midfield engine and late-running goal threat; the all-action superhero who can chip in with 10 goals a season and pull off slide tackles that make the highlight
reels. It never quite worked out for Pogba at United, largely – if you believe his most vehement critics – on account of his hair. McTominay is a different kind
of player with a different kind of skillset. But for all the undoubted leadership qualities of Bruno Fernandes and Harry Maguire, tactically it is McTominay
running the show right now: a development with numerous interesting consequences.

Here he scored his fifth and sixth goals of the season. Previously he has never got more than seven. Where is this coming from?
</item 136>

<item 137>
Top goalscorers of 2023: Cristiano Ronaldo brings up 50 goals with Erling Haaland and Harry Kane also high on list (TalkSport, 2023-12-12T22:36:24+00:00)
He has also found his shooting boots for his country, most notably scoring four in a 5-0 win over Azerbaijan in November.

Lukaku's career seems to have reignited and that has seen him close to claiming a place as one of the highest goalscorers this year.

8 Lukaku ended the Euro 2024 qualifying campaign as top scorer Credit: AFP

4. Erling Haaland (Manchester City/Norway) - 50 goals

No player in Premier League history has made more of an impact following their arrival than Haaland, who broke the goal record for a single season with 36
strikes last term.

He has already been firing in many top-flight goals this term - as well as being the joint-leading scorer from the Champions League group stages.

Just six out of his 50 goals in 2023 have been for his national side Norway, with Haaland helping the Citizens to a historic treble last campaign.
</item 137>

<item 138>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
As the seconds ticked down at the end of a Champions League season‑ender that felt like a gentle, even quite tender, act of sporting euthanasia, the only noise
inside Old Trafford was the sound of the Bayern Munich fans singing an impressively sustained version of Football’s Coming Home. A little later they sang Is
This A Library? Actually, no, it’s more of a museum. They chanted “Auf Wiedersehen” at the departing members of the home support who, frankly, had done pretty
well to stick it out to that point.

The good news for Erik ten Hag at the end of this low-fi 1-0 defeat is that United’s players didn’t lie down and die at Old Trafford. Instead they stood up and
died, running hard and creating a kind of simulacrum of a functioning elite team.

This was not a group of players in revolt or drained of spirit. They looked like what they are, a muddled creation, stitched together out of parts and off-cuts.
</item 138>

<item 139>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
The match on Wednesday is not a knockout game but in truth the scenario is not much different. Defeat against Galatasaray would again end United’s Champions
League’s campaign prematurely while a win, assuming Copenhagen lose against Bayern Munich, would put qualifying for the latter stages back in their hands.
United will face the same atmosphere as they did 30 years ago because the home fans know victory would turn their subsequent trip to Denmark into a potential
shootout for who goes through with Bayern, with the achievement of knocking out a club with the storied history of United only adding to the pleasure.

In 1993 everyone was on a learning curve at United. It was their first return to Europe’s top table after an absence of 24 years. Much of the squad had won the
European Cup Winners’ Cup in 1990‑91 but this was a clear step up.
</item 139>

<item 140>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
32nd minute: McTominay should have his second! Fernandes picks him out beautifully from the left but the Scotsman heads directly at Sanchez. Either side of the
Chelsea goalkeeper and United would have a two-goal lead.

25th minute: Penalty appeal for Chelsea! Sterling drops to the floor after very minimal contact with Victor Lindelof but neither the referee nor VAR buy his
theatrics.

19th minute: GOAL! 1-0 United! Scott McTominay finishes off a scrappy period of play and United have a deserved lead.

18th minute: Silva's block denies Antony the opener. He's not scored at Old Trafford since his debut...

15th minute: It's all gone a bit wild here as neither side appears to have a midfield capable of dictating the play. Chelsea have just had two glorious chances
but Mudryk couldn't beat Onana and Fernandes made a brilliant recovery run to prevent the other attack.

9th minute: SAVED!
</item 140>

<item 141>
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
</item 141>

<item 142>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
Finally you get to manage the everyday metrics on which you will be judged; team, results, style, energy, messaging. Win things, improve players, create a
coherent and happy internal culture: but do it during an unceasing takeover circus while star players sulk and brief against you, while the ghost of Hamlet’s
father still skulks in the eaves. This felt like the end of one thing, perhaps even the beginning of the end of something else.
</item 142>

<item 143>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
17, 2020 Stamford Bridge Chelsea 0-2 Man United League Cup Oct. 30, 2019 Stamford Bridge Chelsea 1-2 Man United Premier League Aug. 11, 2019 Old Trafford Man
United 4-0 Chelsea

Do Man United vs Chelsea have a rivalry?

Although the matches between United and Chelsea have tended to be closely contested, they do not have as fierce a rivalry as the Red Devils do with the likes of
Manchester City and Liverpool, or the west London club holds with neighbours such as Tottenham and Arsenal.

Abramovich's takeover gave Chelsea a new level of wealth that temporarily turned them into the dominant force in the English game, briefly supplanting United,
who had won the title in eight of the previous 12 Premier League seasons.
</item 143>

<item 144>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
The manager’s future

Erik ten Hag’s team are treading water at precisely the wrong moment: as Sir Jim Ratcliffe takes charge of Manchester United’s sporting department before making
sweeping changes in the posts that will directly affect the manager. Richard Arnold has left despite officially staying until the end of the year and into his
role may come Jean-Claude Blanc, the CEO of Ratcliffe’s Ineos Sport, as the man Ten Hag reports to. Ten Hag’s line manager may change too, as Ratcliffe
considers whether a new football director is required, a position held by John Murtough. Ten Hag may have a first clue of his status in Ratcliffe’s new empire
if he is sounded out for his view of a prime factor in his ability to coach and manage the side to success: United’s transfer policy. This leads us to Murtough
…

Will Murtough survive?

The football director has no plans to depart but whether he remains in situ may be a matter for Ratcliffe.
</item 144>

<item 145>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
This is the current reality for United. They obviously have many more issues than the goalkeeper – as illustrated by the goal itself – but a strange season for
Ten Hag’s primary signing only continues. United’s problems meanwhile combined. There were so many errors leading to the goal, to go with all of those that have
characterised this entire European campaign.

That can now be talked about definitively, since it has been decisively ended. It is a low but just part of a decade of disappointment in the competition that
has seen this club rise to its most emotional heights.

This game never threatened to do that. United never threatened at all. They’d been involved in so many ludicrously chaotic matches that the biggest of all ended
up being a non-event.
</item 145>

<item 146>
Pochettino looks past James mistake and stakes future on his ‘Chelsea DNA’ (The Guardian, 2023-10-20T21:30:28+00:00)
That would have been too simple. Rather for their next game at Burnley on 7 October when, according to Pochettino, James was back in contention for selection.

The 23-year-old was not called up by England for the internationals over this past window and the idea was that he would work to be ready for Saturday’s home
derby against Arsenal. And yet there have been stories of an injury setback, even that he may need surgery to get to the root of his hamstring issues.

Pochettino bustled his way through those questions on Friday and the best read on James’s status was that he would be back in the squad for Arsenal, most likely
as a substitute. Gusto is available again after his own suspension. “It [James’s hamstring] is much better,” Pochettino said. “He is progressing well, still not
at his best, 100%. But maybe to help the team at some point …. maybe, he is close to be there.”
</item 146>

<item 147>
Top goalscorers of 2023: Cristiano Ronaldo brings up 50 goals with Erling Haaland and Harry Kane also high on list (TalkSport, 2023-12-12T22:36:24+00:00)
With two games left for City in 2023, Haaland has time to be the overall top scorer, though it remains to be seen if Pep Guardiola will play him against Everton
and Sheffield United.

Haaland has missed City's last five games with a foot injury, but it is believed he could be in contention now to return to action.

8 Haaland is the leading goalscorer in the Premier League this season

2*. Kylian Mbappe (Paris Saint-Germain/France) - 52 goals

Paris Saint Germain's all-time record scorer with 233 goals, it's easy to forget that the ex-Monaco man is still just 24 years old.

He has added even more goals to his tally for Les Parisiens this term, while he has fired in ten times for the French national team.

Mbappe's overall tally of 46 goals for Les Bleus is just ten shy of Giroud's current record.
</item 147>

<item 148>
Carabao Cup fixtures, draws, results, TV channel, and live streams for every round of EFL League Cup 2023/24 (Sporting News, 2023-12-19T22:08:00+00:00)
These ties are two-legged matchups. The first legs will be played in the week commencing January 8, 2024, with the return legs in the week beginning January 22,
2024.

Semifinal first leg

Date Match W/C Jan. 8, 2024 Middlesbrough vs. Chelsea W/C Jan. 8, 2024 Liverpool vs. Fulham

Semifinal second leg

Date Match W/C Jan. 22, 2024 Middlesbrough vs. Chelsea W/C Jan. 22, 2024 Liverpool vs. Fulham

Carabao Cup quarterfinal results

The quarterfinal draw for the 2023/24 Carabao Cup was held at Old Trafford on Wednesday, November 1, after the conclusion of the final match in round four
between Manchester United and Newcastle United.

All matches will took place in the week beginning December 18, 2023.
</item 148>

<item 149>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Stream LIVE, or on-demand after, here ???? https://t.co/wdM7tdgfb9#OptusSport pic.twitter.com/n7dqm1qnUH — Optus Sport (@OptusSport) December 23, 2023

Advertisement

Arsenal led through defender Gabriel’s fourth-minute header from Martin Odegaard’s free kick on Saturday (local time), but Mohamed Salah beat David Raya at his
near post to level in the 29th.

Liverpool came closest in the second half and hit the woodwork twice, through Trent Alexander-Arnold and substitute Harvey Elliott.

Mikel Arteta’s team go into Christmas a point clear of Liverpool and third-placed Aston Villa.

Liverpool defender Kostas Tsimikas broke his collarbone when he collided with Jurgen Klopp on the sideline.

Tsimikas was challenged by Arsenal forward Bukayo Saka and stumbled into Klopp, who fell on top of him.
</item 149>

<item 150>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
5 Ratcliffe already owns Nice in France and Lausanne in Switzerland Credit: AFP

Initially it was hoped the bidding process would be concluded in time for the summer transfer window, but the longer it dragged on, prompting several
large-scale protests from United fans, the more apparent it became that Joel and Avram were reluctant sellers, as revealed by talkSPORT in March.

Sheikh Jassim’s public statement promising to restore United ‘to former glories’ was also seen as thinly-veiled swipe at the Glazers, which did not help his
negotiating hand.

The Qatari banker’s patience finally snapped and his withdrawal from the bidding process at the end of last week has left the pathway clear for Ratcliffe to
complete what he has always viewed as his dream purchase.

WHAT ARE THE NEXT STEPS FOR RATCLIFFE?

talkSPORT understands Ratcliffe, having originally wanted a much larger up-front stake, has an agreement in principle to buy a 25 per cent share in United.
</item 150>

<item 151>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
Martínez then got his second goal after 77 minutes when he confidently finished a pass from Nicolò Barella with a first-time strike.

Martínez completed his hat-trick from the penalty spot with five minutes remaining after Matteo Lovato pulled Thuram’s shirt. He concluded the evening by
converting Carlos Augusto’s cross from 10 yards out.

Inter lead Serie A with 18 points, the same as their neighbours, Milan, who had briefly topped the table earlier in the day after beating Lazio 2-0 thanks to
second-half goals from Christian Pulisic and Noah Okafor. Rafael Leão played a vital role in both goals, with the 24-year-old Portugal international providing
two assists in a menacing display.

Quick Guide How do I sign up for sport breaking news alerts? Show Download the Guardian app from the iOS App Store on iPhone or the Google Play store on Android
by searching for 'The Guardian'.

If you already have the Guardian app, make sure you’re on the most recent version.
</item 151>

<item 152>
Man United vs Fulham: Red Devils determined to get back to winning ways in PL (Insidesport, 2023-11-03T21:58:48+00:00)
Regional commentary in Bangla and Malayalam will be made available for key weekend matches on Star Sports 3 and Star Sports 1 Bangla.Live Streaming – The match
will be live-streamed on Disney+ Hotstar VIP. The fans will have to subscribe to Hotstar’s VIP plan to stream the Premier League matches live. Indian Premier
League fans can also stream the match live on Jio TV.

Live Streaming – The match will be live-streamed on Disney+ Hotstar VIP. The fans will have to subscribe to Hotstar’s VIP plan to stream the Premier League
matches live. Indian Premier League fans can also stream the match live on Jio TV.
</item 152>

<item 153>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 153>

<item 154>
Liverpool vs Everton begins epic Saturday with World Cup semi-final as well as Chelsea vs Arsenal – and it could end with a bang (TalkSport,
2023-10-20T21:34:28+00:00)
And Klopp has a new worry: the Reds are without Andy Robertson after the left-back suffered a shoulder injury while on international duty with Scotland.

His absence could open up a gap in their defence for Everton to exploit.

The Toffees were winless in their first five games, but have since picked up two much-needed wins.

But Everton are up against the odds, having won just one out of the last 25 previous Merseyside derbies.

Liverpool vs Everton is live on talkSPORT at 12:30pm on October 21

9 Sean Dyche's side go into the Merseyside derby as heavy underdogs Credit: Getty

Crystal Palace look to end Newcastle's building momentum

The Magpies have been on an impressive run of form across all competitions, knocking last year's treble winners Manchester City out the Carabao Cup while
defeating Paris Saint-Germain 4-1 in the Champions League.

But Crystal Palace proved to be an unbeatable obstacle for Newcastle last season.
</item 154>

<item 155>
Manchester United out of Europe after defeat to Bayern Munich (The Independent - Sports, 2023-12-12T22:38:05+00:00)
Sign up to Miguel Delaney’s Reading the Game newsletter sent straight to your inbox for free Sign up to Miguel’s Delaney’s free weekly newsletter Please enter a
valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our
privacy notice Thanks for signing up to the

Football email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Another infamous European night at Old Trafford. It should be a landmark low, but almost the most deflating element of this 1-0 defeat to Bayern Munich was how
grimly routine it all felt.

Manchester United, one of the grandest and richest names in this competition, have again gone out of the Champions League at the group stage. It is the third
time it has happened since Sir Alex Ferguson, meaning it’s their most common round of exit in that period.
</item 155>

<item 156>
Top goalscorers of 2023: Cristiano Ronaldo brings up 50 goals with Erling Haaland and Harry Kane also high on list (TalkSport, 2023-12-12T22:36:24+00:00)
Santiago Gimenez (Feyenoord/Mexico) - 39 goals

One of the most exciting strikers in world football, the 22-year-old has taken European football by storm.

Joining Dutch side Feyenoord in the summer of 2022, he fired Arne Slot's men to the Eredivisie championship with 15 goals.

With 20 goals this season along with two strikes for Mexico, it's clear to see why Arsenal, Tottenham and Chelsea have all been linked with a move.

8 Gimenez seems destined for a big move in the near future Credit: Getty

5. Romelu Lukaku (Roma/Belgium) - 40 goals

After reuniting with Jose Mourinho at Roma in the summer, Lukaku has found his goalscoring form once again.

The Belgian has been firing back in Serie A following another loan move from Chelsea, netting in almost all of his starts this season.
</item 156>

<item 157>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
Even if you’re not playing well, if the team is not playing well, or you’re not playing to the standards you expect, you still have to win – so find a way to
win, be pragmatic.”

United have been so of late, claiming victories over Sheffield United, Brentford and FC Copenhagen in their last three matches. But Ten Hag’s “depends on the
opposition” and “how good is the team around him” comments sound like hints. In contrast to Inter’s Simone Inzaghi, the United manager may harbour doubts about
deploying Onana high up the pitch against City.

The Dutchman is still building his team and may be wary of the uneven form of United’s new keeper. Bought for £47.2m, Onana arrived on a ticket of being a
high-grade shot-stopper, technically impressive too with the ball at his feet. But until impressing against Brentford and Copenhagen, Onana had bombed, costing
United goals and points.
</item 157>

<item 158>
Top goalscorers of 2023: Cristiano Ronaldo brings up 50 goals with Erling Haaland and Harry Kane also high on list (TalkSport, 2023-12-12T22:36:24+00:00)
Al Nassr striker Cristiano Ronaldo looks set to be the top scorer in 2023 after his Boxing Day double against Al Ittihad.

The 38-year-old may have swapped Europe for the Middle East, but he has showed no signs of slowing down in Saudi Arabia.

8 Ronaldo has been in lethal form for club and country in 2023 Credit: Getty

Ronaldo linked up with Al Nassr in the winter transfer window after parting ways with Manchester United following his explosive interview with Piers Morgan.

Liverpool legend Jamie Carragher described the five-time Ballon d'Or winner's switch to the Gulf nation as a 'sad end' to his career, but Ronaldo continues to
prove his doubters wrong.

But he isn't the only star that has been in great form, with players across Europe banging them in for fun.
</item 158>

<item 159>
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
</item 159>

<item 160>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
Photograph: Adam Vaughan/EPA

They held the ball nicely, probed in neat, clipped, mannered attacks. A lot seemed to hinge on how desperately Bayern felt the need to twist that scalpel,
whether they could really be bothered to take this thing to the wall. United defended well. Their waves of pressing drew waves of applause. Everyone here seemed
to be trying.

But with 58 minutes gone Copenhagen scored and United’s hopes began to slip beneath the waves. Just over 10 minutes later Bayern made it 1-0 in Manchester.
Kingsley Coman got it, granted a huge expanse of time and space in front of the United goal, enough to set himself, as though taking a penalty, and belt the
ball into the corner. The moment was made by a delightfully sneaky round‑the‑corner pass from Kane. After all that pressure, all that tender hope, it looked a
bit like a training goal.
</item 160>

<item 161>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
However, as the 2022/23 season progressed and results weren't as easy to come by, Nagelsmann switched to a 3-2-4-1 formation. This allowed him to deploy the
likes of Alphonso Davies and Kingsley Coman very high up the pitch to provide width, while letting Jamal Musiala and Thomas Muller cook centrally behind a
striker.

That 3-2-4-1 formation is flexible horizontally, as it allows one full-back to push high up the pitch while the other slots in along the back line, and thus
sees the two central No. 10 players alternate pushing wide or pinching in to compensate.

This tactical setup is becoming popular with top-tier coaches across Europe, and has been used at various stages by the likes of Pep Guardiola, Stefano Pioli,
Mikel Arteta, Edin Terzic, and many others.
</item 161>

<item 162>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Already a top tier European owner of OGC Nice, there has been some success, but nothing compared to their French riviera neighbours, where Ratcliffe appears set
to look for inspiration.

Paul Mitchell recently left the principality of Monaco, but he could well be back there in meetings with Ratcliffe who is planning to appoint a sporting
director.

Mitchell fulfilled that role at Monaco after previous stints at Leipzig, Tottenham, Southampton and MK Dons, becoming one of football’s most respected
executives.

A former player in England’s lower leagues, Mitchell was previously linked with Chelsea and Liverpool, and much like Ratcliffe, he’s also from Greater
Manchester.

Starring mainly for Wigan and MK Dons, it was with the latter where Mitchell was moved upstairs, and made his first big move by spotting future England regular
Dele Alli after being named their head of recruitment in 2010.
</item 162>

<item 163>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Theirs was another colossal effort, a far better performance than at Everton or Tottenham, but while Eddie Howe had the luxury of one attacking substitute – in
Alexander Isak – three replacements combined for Milan’s decider: first Luka Jovic found Noah Okafor and he picked out Chukwueze, who placed a shot past Martin
Dubravka.

It was a sign of Newcastle’s determination to win, not to settle for the point and the Europa League place, that they were short-staffed at the back because
centre-back Fabian Schar had charged into the Milan box in open play. Likewise, in a frantic finale, they almost conceded a third: with Dubravka out of his
goal, Theo Hernandez almost scored from the halfway line and Fikayo Tomori hit the post.

As they wonder what might have been, they can reflect on the turning point of Pulisic’s strike, around the time Warren Zaire-Emery drew Paris Saint-Germain
level against Borussia Dortmund.
</item 163>

<item 164>
Top goalscorers of 2023: Cristiano Ronaldo brings up 50 goals with Erling Haaland and Harry Kane also high on list (TalkSport, 2023-12-12T22:36:24+00:00)
In the final year of his contract at Parc des Princes, Real Madrid are favourites to secure a free transfer next summer, but they face competition from
Liverpool.

PSG have no games left to play in 2023 due to the French winter break, with Mbappe therefore unable to catch Ronaldo.

8 Mbappe has enjoyed a stunning 2023 having scored 52 goals for club and country Credit: AFP

2*. Harry Kane (Bayern Munich/Tottenham/England) - 52 goals

A stunning 2022/23 season saw Bayern splash out over £100m to sign the Spurs legend in August.

And Kane has repaid the Bundesliga club's faith having broken a number of records with his 25 goals so far this season.

The leading scorer [22 goals] in the German top-flight, the Three Lions skipper set a new Bundesliga record last month by finding the back of the net 17 times
in his opening 11 outings.
</item 164>

<item 165>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
Indeed, Ratcliffe wants United back at "the very top of world football".

The Sporting News has laid out all the options should Man United move on from Ten Hag and look for a new beginning, in the hopes of salvaging the 2023/24
season.

MORE: How Man United produced their worst Champions League group stage in 18 years

Man United next manager: Assessing candidates to replace Erik ten Hag

If Manchester United decide to pull the plug on Erik ten Hag's managerial tenure at Old Trafford, there aren't any perfect options for his replacement.

That allows us to speculate some as to who could slot in as the next man hoping to take United back to former glories, which still evade the club since the
departure of Sir Alex Ferguson over a decade ago.

Zinedine Zidane

The former Real Madrid manager has been out of work since departing the Spanish club in 2021, clearly waiting for the right position to open up.
</item 165>

<item 166>
Everton players and fans will be fired up by points penalty, asserts Sean Dyche (The Guardian, 2023-11-24T22:30:32+00:00)
Everton fans have a series of protests against the Premier League planned for Sunday’s home game against Manchester United, when a win could possibly lift
Dyche’s team out of the bottom three. After several years of division at Goodison Park, certainly in terms of the fanbase and the club’s hierarchy, the
punishment has created a collective siege mentality that Dyche wants his team to utilise.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

He said: “I couldn’t wait [for Sunday] anyway because obviously we are on a good run of form – forget about all this.
</item 166>

<item 167>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Only leaving the side to reach the pinnacle of his job, finally stepping up from a head of recruitment to become sporting director at Monaco, Mitchell showed
just how big picture he is with an interview in 2021.

“I want to continue to drive standards in each and every department,” he said. “Psychology, sports science, nutrition, medicine, the way we travel, the way we
refuel.

“Everything, every element I think we need to keep pushing to its maximum to try and be the best we possibly can.”

Having worked in football management for over a decade, Mitchell’s career has always been about the long term for his club’s, with the young signings he’s made
often only paying off after he’s left.

One in particular was 2022/23 Premier League top scorer Son, who perfectly sums up his philosophy.

“I took quite a lot of criticism in my first year at Tottenham for some of the decisions and Sonny was kind of at the centre of that,” he explained.
</item 167>

<item 168>
England choose survival over oblivion and a chance of summer trip to France | Jonathan Liew (The Guardian, 2023-12-01T22:57:40+00:00)
James had a hand in all three goals, and as Toone ghosted in at the far post to provide the final flourish, Wembley screeched out one last call to arms, one
last push, one last effort.

For all this, it is probably worth pointing out that for large parts of the game England were not very good. And we were reminded that for all their creativity
and verve going forward perhaps the biggest flaw in this side is a lack of presence in the two penalty areas, the physicality and the alpha energy to do the
grunt work, to convert the crosses and to head them away.

Jess Carter had a poor game and was withdrawn for Esme Morgan after half-time, Alex Greenwood over-committed for the first Dutch goal and even the
all-conquering Mary Earps plummeted to Earth with a poor first-half error.

But beyond personnel, a basic brittleness seems to have crept into this team, a sense of melting surfaces and cracks in the ice.
</item 168>

<item 169>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
The England captain is the forward United neglected to bid for in the summer. The one they did buy, Hojlund, has at least struck in the Champions League but in
domestic competitions he has been outscored 18-0 by Kane.

Yet a rookie centre-forward is not the culprit in chief. For Ten Hag, this has been a chastening setback; with Sir Jim Ratcliffe set to finalise his investment,
with United listing in the Premier League, the chances are the Dutchman has managed them in the Champions League for the last time.

Go back four years and it required a 96th minute goal by Lucas Moura to stop him from reaching the final. Now the less heralded Lukas Lerager signalled United’s
demise, putting Copenhagen ahead against Galatasaray when United needed a draw to preserve their own chances of qualification; that, and a victory over Bayern.
</item 169>

<item 170>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
MORE: Man United's incredible run of home cup draws

Man United vs Chelsea head-to-head record, all-time results

United have the edge in the historical head-to-head, helped by their run of seven wins and only one defeat in the first 12 meetings between the teams, from 1905
to 1913.

One of Chelsea's best runs in the fixture came after Roman Abramovich took over the club in 2004. From the start of the following season, United lost five and
won one of the nine games between the teams.

The game has provided the FA Cup final on three occasions, Chelsea winning the most recent of those through Eden Hazard's penalty in 2018.

Hazard scored the only goal of the game to repeat the scoreline when Chelsea beat United in the final after extra time in 2007, avenging a 4-0 defeat to Sir
Alex ferguson's side in 1994.
</item 170>

<item 171>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
There was not even the sense of heroic failure that accompanied their quarter-final exit to Bayern in 2010. There was just crushing failure. Because it wasn’t
Bayern who eliminated them. It was Galatasaray, who won at Old Trafford and scored six goals over 180 minutes against United. It was FC Copenhagen, who
qualified instead of them. Rasmus Hojlund’s former club will be in the last 16. His current one won’t. Copenhagen will be the anomalies in the draw, the
outsiders with the spot that had seemed reserved for United.

Manchester United’s defeat means they miss out on a spot in the Europa League (PA)

Instead, they are cast out of continental competition altogether. Europe’s sinking superpower have become just the fourth English team to prop up a Champions
League group when it concluded. There was something predictable about the manner of their demise; their defence was unlocked by Harry Kane, with a lovely flick.
</item 171>

<item 172>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
28 PSG 1-1 Newcastle Nov. 28 Milan 1-3 Dortmund Dec. 13 Dortmund 1-1 PSG Dec. 13 Newcastle 1-2 Milan

Group G

Team GP W D L GD P 1. Man City (Q) 6 6 0 0 +11 18 2. RB Leipzig (Q) 6 4 0 2 +3 12 3. Young Boys 6 1 1 4 -6 4 4. Red Star Belgrade 6 0 1 5 -8 1

Manchester City and RB Leipzig confirmed their knockout places after four games played and City's 3-2 comeback win over the Bundesliga team on November 28
clinched top spot in Group G for Pep Guardiola. Young Boys drop into the Europa League.

Results

Date Fixture/Result Sept. 19 Young Boys 1-3 RB Leipzig Sept.
</item 172>

<item 173>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
In the event he does return quickly, he's been heavily linked to Real Madrid as a possible replacement for the Carlo Ancelotti, who is expected to become the
next permanent Brazil head coach.

It's hard to imagine that Scaloni, who seemingly craves stability and routine, has no experience at club level, and lacks ties to the Premier League or Old
Trafford (beyond a brief loan spell with West Ham as a player in 2006) would be a match for Manchester United in any capacity.

Gareth Southgate

You can sense a trend here as another currently employed national-team manager is mentioned in England boss Southgate. While he's been linked to the United job
before, it would take a perfect storm for him to be installed, whether on a permanent basis or as an interim stopgap option.

Some believe he could be considered next summer once the Euros are over: it has been speculated that Southgate could leave his England post following next
summer's tournament, with his contract expiring in December next year.
</item 173>

<item 174>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
United now have to beat Bayern Munich and hope Galatasaray draw with FC Copenhagen on the final matchday to progress, and it's the third time in the Champions
League this season that they have been in a winning position and then failed to emerge victorious.

Eight points have been dropped when they've been in the lead, and no other team has suffered a worse fate this term.

Captain Fernandes appears to be fed up of their inability to hold onto results as he told TNT Sports: "Every time we concede a goal we had many chances to score
again.

"I think at the end of the game we had like four chances to score a goal but we have to get our heads up and understand that sometimes it's about finding
another pass, finding the player that is free.

"Trying to get the best one in the best position and take the chance ourselves, we have to look for the team first and after, for ourselves."
</item 174>

<item 175>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Newcastle failed to clear as the ball ricocheted around their box before Olivier Giroud found Pulisic to poke in a shot. The American had been a target for
Newcastle last January; how they must now regret the fact he joined Milan in the summer.

Then, with 11 minutes remaining, Rafael Leao sprinted clear and shot against the post. If this had threatened to be the derby of the depleted, Milan had Leao
back for the first time in a month. Newcastle had Callum Wilson able to start, but their goal came from a less regular source, with a thunderbolt from
Joelinton.

Joelinton thumped home Newcastle’s goal (Reuters)

One of the great success stories of Howe’s reign, the misfit forward who was reinvented as a talismanic midfielder gave Newcastle a deserved lead. Joelinton’s
rasping, rising shot from the edge of the box flew past Mike Maignan. He had taken Miguel Almiron’s pass and teed himself up.
</item 175>

<item 176>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
Nostalgia underpinned Solskjaer’s management. Ten Hag cannot call upon his personal history in such a way; the Champions League final he almost reached was with
Ajax. His past does not offer the protection that means his name will always be sung at Old Trafford.

And, 24 years after Solskjaer’s stunning intervention, another United Champions League campaign finished against Bayern Munich. Not in glory, but ignominy. Like
Solskjaer, Kingsley Coman has a winner in a Champions League final; this time the winger finished off United, condemning them to a seventh home defeat of the
season. In a sense, it may have been the most respectable: United were vaguely competent on the night, but utterly incompetent over the course of a wretched
campaign.

There was no hint of a repeat of their most famous comeback against Bayern, ensuring Solskjaer’s name will forever be bracketed with Teddy Sheringham’s.
</item 176>

<item 177>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
Manchester United would love a repeat of last season's 4-1 home win over Chelsea when the Blues visit Old Trafford this Wednesday.

The pressure on United has grown again following their lacklustre 1-0 defeat at Newcastle on Saturday and another setback against a Chelsea side – who beat
Brighton & Hove Albion 3-2 the following day – would worsen the misery around Old Trafford.

Two heavyweights of world football, United and Chelsea are two of only seven teams to have won the modern Premier League and are only behind Liverpool when it
comes to English success with European trophies.

Chelsea's recent record against United is poor, but they have won the Premier League twice since United last did so in the 2012/13 season and could exploit the
poor form of Ten Hag's side here.

The Sporting News looks at a rivalry that stretches back decades and has been sharply in focus over recent years.
</item 177>

<item 178>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
He was heavily rumoured to be in line for the France position once the 2022 World Cup finished, but Didier Deschamps surprised many by signing a new contract.

Zidane would be a top choice for United, as he would be for many top clubs with a managerial vacancy, but there's questions around whether he would be open to
signing on. The 51-year-old told Marca back in June of 2022 that he isn't exactly thrilled about a Premier League job due to the language barrier.

When asked specifically about a possible job opening in Manchester, Zidane said: "I understand English, but I don't master it completely. I know that there are
coaches who go to clubs without speaking the language, but I work in a different way. Many elements come into play to win. It is a global context." Does he
still feel the same way?
</item 178>

<item 179>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
Names that don't make sense as next Man United manager

Julian Nagelsmann

While the German's name has come up in betting circles as a possibility for the next Manchester United manager, there's no sense to this actually taking place.
Nagelsmann was only recently hired as the head coach of the German national team, meaning there's no chance he is available until after Euro 2024 at the
earliest, and in that case, it's likely that Germany flopped at their own tournament, meaning his hire would probably be quite sour. This one just doesn't add
up.

Lionel Scaloni

While it's conceivable that the Argentine could become available at a moment's notice amid speculation of his potential exit with the defending World Cup
champions, this feels an unlikely pairing. Should he indeed leave Argentina, Scaloni has been open about his mental fatigue and is likely to take some time off
from management.
</item 179>

<item 180>
Man United vs Fulham: Red Devils determined to get back to winning ways in PL (Insidesport, 2023-11-03T21:58:48+00:00)
The fears came true and they lost 3-0 in the Manchester derby. They had some hope in their next match in the EFL Cup round of 16 match against Newcastle United.

The boys in blue 🤩 pic.twitter.com/0awNdmkXtT — Manchester City (@ManCity) November 3, 2023

Especially since they defeated the Magpies last term in the final of the EFL Cup. However, the reigning Carabao Cup champions could not defend their title any
longer. They lost by another 3-0 margin to Newcastle United. With 5 wins and 5 defeats in the domestic league, they are now sitting in 8th position in the
table. It still seems that coach Erik Ten Hag has the backing of the management. However, he will still have to pull up his team from the doom as soon as
possible.

Fulham are in a worse situation than the Red Devils.
</item 180>

<item 181>
Man United next manager: Assessing candidates to replace Erik ten Hag if Red Devils sack Dutch boss (Sporting News, 2023-12-13T20:52:15+00:00)
The 44-year-old Italian has led the tiny club to new heights, qualifying for the Europa League for the first time in club history and establishing themselves as
top-four contenders, building upon the success under Graham Potter. Yet could Potter's failure at Chelsea cause some trepidation around another Brighton success
story moving on up?

Michael Carrick

This list wouldn't be complete without mention of the likeliest of those with direct Manchester United links. Former United midfielder Michael Carrick, who made
316 appearances for the club over a 12-year Old Trafford tenure, is at Championship club Middlesbrough, his first permanent managerial appointment. They sit
11th in the second tier as of mid-December, just three points back of the playoff spots in a crowded top half.

Carrick's lack of experience is glaring, but hiring someone with deep knowledge of the club could be very enticing, and the fact he hasn't bombed in his first
job is notable.
</item 181>

<item 182>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Stream LIVE, or on-demand after, here ???? https://t.co/09W1bq24Ur#OptusSport #PL pic.twitter.com/IcKGdmJv4O — Optus Sport (@OptusSport) December 23, 2023

Manchester United legend Peter Schmeichel lashed the team’s lack of a plan and blasted them for looking slow against the Hammers.

“It was just in many ways irrelevant. There was no plan to it,” he said. “West Ham got an easy win which is a little bit silly to say.

“When I look at the team, I don’t know what the identity of the team is. What is the style of play, what’s the plan?
</item 182>

<item 183>
Carabao Cup fixtures, draws, results, TV channel, and live streams for every round of EFL League Cup 2023/24 (Sporting News, 2023-12-19T22:08:00+00:00)
The 64th edition of the League Cup (also known as the Carabao Cup after its sponsor) got underway on August 8 and we're now at the semifinal strage.

After the Community Shield won by Arsenal on August 6, the League Cup will be the first domestic trophy of the 2023/24 season awarded with the final to take
place on Sunday, February 25, 2024 at Wembley Stadium in London.

Manchester United are the holders of the trophy after defeating Newcastle United in the 2023 final. Last season's finalists met in round four after being draw
against one another, with the Magpies gaining revenge.

In addition to silverware, the winner of the EFL Cup earns a place in the 2024/25 UEFA Conference League playoffs with a chance to qualify for the group stage
of that European cup competition.

How does the Carabao Cup work in 2023/24?
</item 183>

<item 184>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
after newsletter promotion

Liverpool manager Jürgen Klopp, pictured during training on Friday, says his side ‘is a very talented group, a creative group … but we have to organise
protection’. Photograph: Andrew Powell/Liverpool FC/Getty Images

“I like to build a team from the defensive side,” he said. “I’m not sure it’s possible again nowadays when you’re in the middle of something. Imagine if we kept
clean sheets but didn’t create. You have time for these things when you are new [to a club], when things are under average before you come in and you are 14th.
Then everyone is happy when you get some results. We are not like that. Our team is not set up like that. We have a really talented group, a creative group in a
football sense, and we have to use that. But we have to organise protection. That goes step by step.

“There are a lot of new things for the boys to consider and that takes time.
</item 184>

<item 185>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Christian Pulisic’s equaliser threatened to condemn them to the Europa League. Samuel Chukwueze’s winner instead meant that spot goes to AC Milan. The group of
death went down to the dying minutes, but Newcastle have perished. They had savoured a return to Europe but there will be no continental trips for them in the
spring of 2024.

And, after Kylian Mbappe’s controversial 98th-minute leveller in Paris, they can rue the loss of another lead. Once again, they may feel entitled to believe
they should have won, but for different reasons. For much of the night, they were rampant and had Milan reeling. Yet, last season’s Champions League
semi-finalists hung in the game, scored twice and hit the woodwork twice more. For Newcastle, a third consecutive defeat may come with the sense that their
injuries came at a cost.
</item 185>

<item 186>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
Three points off the top, three goals scored in every Premier League home game, a 100% record in all competitions at Anfield, cruising through the Europa League
group stage and individuals shining; it is fair to say Liverpool have surpassed the pre-season expectations of a new-look team. It is not unreasonable of Jürgen
Klopp, however, to expect much more as the season develops.

“You saw so many teams here growing in the direction we wanted and all became better step by step or the manager had to go,” said Klopp on the demands of his
particular job. “We will try together to get better step by step and show our real face more often than not.”

The 243rd edition of the most played derby in English football offers an ideal opportunity for Liverpool to grant Klopp’s request given the one-sided nature of
the fixture on his watch, regardless of another early kick-off after an international break playing havoc with preparations.
</item 186>

<item 187>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
United have done little learning in recent times, repeating the same failures in Europe’s elite competition. It would not be a disgrace to lose against a good
Galatasaray team, especially given Erik ten Hag is missing key players, but if the worst does happen, everyone will need to come out of the experience stronger.
Regardless of the result, it should be a night of education when it comes to the demands of the Champions League.

Six of United’s squad that failed in 1993 went on to win the competition six years later. “It did galvanise us,” says Mike Phelan, who started in central
midfield 30 years ago. “Winning the Cup Winners’ Cup took us to another level and we felt pretty comfortable with each other and felt we could develop into a
serious team, and I think going into the Champions League was one of those moments where we expected to do well – the experiences along the way were great and
took us to the next level further down the line.
</item 187>

<item 188>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
Erik ten Hag smiles when asked if André Onana can be the “holding midfielder” for Manchester United described in Uefa’s technical report of the goalkeeper’s
display for Internazionale in May’s Champions League final.

“First the job of a keeper is to save, is to [guard] his goal, that’s his main job and don’t forget this,” says United’s manager. “But, yeah, he is a keeper who
we can use as an extra player and if we are developing [more] he can be more progressive and even higher up the pitch – an extra player, so that’s an
advantage.”

Onana’s last game for the Italian club was the 1-0 defeat by Manchester City in Istanbul as United’s crosstown rivals claimed a first Champions League and so
clinched the treble. Yet if he has recent experience of facing Pep Guardiola’s side, the 27-year-old will be a derby debutant against City in Sunday’s 191st
edition of the local squabble that will attract a global audience of millions.
</item 188>

<item 189>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
Chelsea have won the Champions League and Europa League twice each, while United have won the former trophy three times and the latter once.

United's tally of 12 FA Cup triumphs is eight more than Chelsea have claimed, but both sets of supporters will be hoping their teams can become superpowers
again after barren periods by their 21st-century standards.

The rise of mega-wealthy Manchester City to become arguably the best team in the world has not helped, and nor has Liverpool's resurgence under Jurgen Klopp.
United finished well off the pace albeit in a respectable third at the end of 2022/23, a season in which Chelsea came 12th – their lowest final position for 29
years.
</item 189>

<item 190>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
They still have the FA Cup, and the extended pursuit of fourth or even fifth place, although the state of the coefficient means the thing that might keep
Manchester United out of Europe next season could be Manchester United being so bad in Europe this season. Maybe City can revive their fortunes by winning the
Champions League again.

Ten Hag will take the blame of course for the early exit and plenty of mistakes have been made, not least in the players the manager has been allowed to sign.
In reality assessing the job any United manager does with this team involves applying a series of filters. To be United manager is to undertake three concurrent
roles.

First you must manage the past, which is constantly in the room and which skews every act, achievement and expectation. Second you must manage the dysfunction
of the present, which expresses itself in every detail from a leaking stadium roof to the deep ills of a playing squad peopled with squatters and long‑term
missteps.
</item 190>

<item 191>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The baseball season for the New York teams didn’t turn out to be their most successful one. Both the New York Mets and the New York Yankees failed to make it to
the playoffs and came under scrutiny as the highest spenders in the league. But the level of accounting has come higher for the 27-time winners because of the
highest expectations. The management has comprehended the situation and is actively seeking to make changes for the 2024 season. Be it trimming the squad and
releasing a few players, including superstar Gleyber Torres, they look to bring about changes. But given that they are already short on options, it brings up
the question: Is the move justified?

America’s Favorite Video Today

Although it was a decent season for the second baseman, the lack of consistency brought Torres under scrutiny for changes for the upcoming season. Also, given
he is currently in arbitration with the Yankees, it adds to his trade chances.
</item 191>

<item 192>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
But it is over, and they are left to wonder about what might have been.
</item 192>

<item 193>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Two years later he joined Southampton in the same role, and that’s where he really began to show off, landing the Saints a number of players who would not only
go on to become Champions League regulars, but make the club a fortune and ensure a Premier League best finish.

Showcasing his skills in casting his scouting net far and wide, Sadio Mane, Dusan Tadic, Graziano Pelle, Dejan Lovren and Victor Wanyama all went on to secure
Southampton a bright future, and Mitchell a promotion to Tottenham in 2014.

6 Mane was one of Mitchell's early successes

6 But there's been many more Credit: Getty

The north London side had just unsuccessfully splurged their world record £85million from Real Madrid for Gareth Bale, and it looked like Mitchell couldn’t have
picked a worse time.
</item 193>

<item 194>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
That raises doubts over the future of current sporting director John Murtough and chief executive Richard Arnold, although manager Erik ten Hag is believed to
be on a solid footing despite United’s poor start to the season.

Expect Sir Dave Brailsford, the mastermind behind Team GB’s cycling success at the London 2012 Olympics and director of sport for Ratcliffe’s company INEOS, to
have a prominent role in any reshuffle.

Ratcliffe also has ambitious plans to upgrade Old Trafford and turn it into a 90,000-seat stadium.

He wants the deal ratified in time for the January transfer window, however due to FFP concerns, there is no guarantees United will be able to spend big.

Despite the fact he turns 71 a day before the board meeting, it appears Ratcliffe’s plans centre around long-term stability and success rather than a short-term
turnaround in United’s fortunes.
</item 194>

<item 195>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
It was achieved in the commanding 3-0 defeat of an in-form Aston Villa early last month, a performance that carried echoes of Liverpool at their dominant best
under Klopp, but other highlights, even in victory, have been interspersed with lapses. The manager believes some instability is inevitable given this summer’s
midfield rebuild.

“Yes it is [a factor] but we’ve also changed between games quite a lot because of the amount of games and we’ve been interrupted by international breaks twice
now,” he said. “If it is a more settled team it doesn’t make that much of a difference because we are much more used to each other and that is not the case yet.
As a group we have to become consistent but you do it step by step.

“It is not too long ago that we had the problem of performing on a really high level until we didn’t perform at all any more; we were 1-0 or 2-0 up in a game
and all of a sudden we came under pressure. Crazy.
</item 195>

<item 196>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
Previously he has never got more than seven. Where is this coming from? Partly from the fact that opponents have still not quite cottoned on to McTominay’s goal
threat, those late runs to the far post, the blur on the edge of the 18-yard box that you don’t spot until it’s too late. But partly, too, it is a function of
how Ten Hag is using him.

Erik ten Hag (right) and Mitchell van der Gaag, his assistant, talk tactics during the game. Photograph: Ash Donelon/Manchester United/Getty Images

Unlike his previous more conventional midfield roles, these days McTominay basically has a licence to create overloads wherever he finds them. Against low
blocks and structured defences – and nobody is remotely accusing Chelsea of possessing one of those – he provides the extra body in a tightly marked penalty
area.
</item 196>

<item 197>
Michigan conquers Ohio State again, but the story is far from over for 2023 Wolverines (Sporting News, 2023-11-25T23:20:56+00:00)
They have, and the last two years ended with victories in the Big Ten championship game before losses to Georgia and TCU in the CFP semifinals. The NCAA
investigation will continue, but if Saturday proved anything, the Wolverines will play out the rest of the season on their terms.

This Michigan story is far from over, and Harbaugh returns Monday.

Boom, indeed.
</item 197>

<item 198>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
In 2020‑21, they lost their final two group games and were eliminated, while back in 2015-16, Wolfsburg won the deciding group match to knock out United.

Mauro Icardi celebrates scoring the winner for Galatasaray in their 3-2 win at Old Trafford in early October. Photograph: Darren Staples/AFP/Getty Images

When it comes to pressure in the Champions League of late, United do not cope well and there are few events trickier than a night in Istanbul. Pallister smiled
at a bell boy at the team hotel and got a finger across the throat in response, Brian McClair had a cleaner bang on his bedroom ceiling in the night and other
players received numerous phone calls to disrupt their sleep. The current squad could face the same level of malevolence and need to be prepared.

United have done little learning in recent times, repeating the same failures in Europe’s elite competition.
</item 198>

<item 199>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
9th minute: SAVED! It's a woeful penalty from Fernandes and Sanchez makes an easy diving save to his right.

7th minute: PENALTY! It's United who are rewarded for their bright start as Antony was brought down by Enzo Fernandez in the box. Chris Kavanagh originally
waved play on, however, VAR instructed him to take a look at the monitor and the referee gives the penalty.

4th minute: Sanchez makes a great save to deny Hojlund the opener, who was well found by Luke Shaw.

3rd minute: Dalot picks out Fernandes on the edge of the box who blasts well over the bar with a first-time strike.

1st minute: The visitors get us underway.

15 mins until kickoff: The teams have headed down the tunnel here at the Theatre of Dreams and kickoff is next...

30 mins until kickoff: The warm-ups are underway at Old Trafford on a chilly night.
</item 199>

<item 200>
Champions League permutations, scenarios: What teams need to qualify from groups for 2023/24 Round of 16 stage (Sporting News, 2023-12-12T21:28:00+00:00)
Paris Saint-Germain join them in the knockouts after a 1-1 draw between the teams at Signal Iduna Park — a result that also confirmed Dortmund as group winners.

Newcastle were briefly in second spot during the final matchday before letting their lead slip to AC Milan, who snatched the Europa League spot in the process.

The Rossoneri finished level on points with PSG but behind them based on their head-to-head tiebreaker.

Results

Date Fixture/Result Sept. 19 Milan 0-0 Newcastle Sept. 19 PSG 2-0 Dortmund Oct. 4 Dortmund 0-0 Milan Oct. 4 Newcastle 4-1 PSG Oct. 25 PSG 3-0 Milan Oct. 25
Newcastle 0-1 Dortmund Nov. 7 Dortmund 2-0 Newcastle Nov. 7 Milan 2-1 PSG Nov. 28 PSG 1-1 Newcastle Nov. 28 Milan 1-3 Dortmund Dec.
</item 200>
=== END ITEM id=406510e41854403f ===
