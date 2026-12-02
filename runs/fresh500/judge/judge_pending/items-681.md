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

=== ITEM id=5f8198847f21fd2f ===
Gold sentences and facts:
Sentence 0: “It’s not the NHL that he was playing in the last few years,” Davidson said, “but the level of performance and how he could control a game and dominate a game in junior — it indicated he was going to be able to do that at some point in the NHL.
  Fact 0.0: Davidson said the player was not playing in the NHL in the last few years.
  Fact 0.1: Davidson said the level of performance showed the player could control a game and dominate a game in junior.
  Fact 0.2: Davidson said this performance indicated the player was going to be able to do that at some point in the NHL.
Sentence 1: There, he helped guide more than a few future NHL stalwarts — namely Mattias Ekholm, Ryan Ellis, Filip Forsberg, Calle Järnkrok, Viktor Arvidsson, and Kevin Fiala, among many others.
  Fact 1.0: The player helped guide more than a few future NHL stalwarts at that place.
  Fact 1.1: Mattias Ekholm, Ryan Ellis, Filip Forsberg, Calle Järnkrok, Viktor Arvidsson, and Kevin Fiala were among the future NHL stalwarts guided there.
  Fact 1.2: Many other future NHL stalwarts besides those named were also guided there.

Retrieved items:
<item 1>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Korchinski was the No. 7 overall pick in the 2022 draft, one of three first-round selections by Chicago that year. He played his junior career with the Seattle
Thunderbirds of the WHL.

7:36 p.m. — You want to talk confidence? How about going without a bucket in warmups? Bedard is rocking the no-helmet look ahead of his NHL debut.

Connor Bedard going with the no-helmet look during pregame warmups. #Blackhawks pic.twitter.com/qrr93vlMsh — Charlie Roumeliotis (@CRoumeliotis) October 10,
2023

7:33 p.m. — A stick may be important when playing the game of hockey.

Note to self:

Don't forget your stick ahead of your NHL debut. pic.twitter.com/guzVprRXfY — Sportsnet (@Sportsnet) October 10, 2023

7:02 p.m.
</item 1>

<item 2>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
9 pick) went first, and Turk could tell he was a talented and hard-working player with a good shot and real promise.

Then, on Connor’s turn, Turk placed him in a position and watched how he got the puck ready to shoot. Only Connor didn’t stickhandle and prepare for the shot,
he just took the puck and shot it right away.

After watching him run through the same number of shots as Nate did, Turk spoke for the first time.

“Timeout one second, just give me a second here, I’m just trying to see what you’re doing so I’m going to have you take an extra few shots so that I can analyze
where the puck’s starting and where it’s finishing,” he said.

Another round later, he knew that this Connor kid, whose last name he still didn’t know and who was then 16, was very different from even his high-end peers
simply by his proficiency in shooting from a “frontal position.”
</item 2>

<item 3>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
MORE: Watch Blackhawks vs. Penguins live on Fubo (free trial)

The Sporting News provided updates and highlights from Connor Bedard's NHL debut in the Blackhawks vs. Penguins game.

Blackhawks vs. Penguins score

1 2 3 F Blackhawks 0 1 3 4 Penguins 1 1 0 2

Blackhawks vs. Penguins live updates, highlights from Connor Bedard's NHL debut

All times Eastern

Final: Blackhawks 4, Penguins 2

10:50 p.m. — The Blackhawks score four unanswered goals to come from behind and take down the Penguins on opening night. Bedard was as advertised in his debut,
picking up his first NHL point in the process. The third period struggles continue over from last season for the Penguins.

10:48 p.m. — Jarry back to the Pittsburgh bench again for the extra attacker.

Blackhawks 4, Penguins 2

10:48 p.m. — GOAL!
</item 3>

<item 4>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
— GOAL! Ryan Donato slips home a rebound from the top of the crease to put Chicago on the board, and Bedard has his first NHL point, picking up a secondary
assist on the tally. Alex Vlasic walks in off the wall and puts a low shot on Jarry that is saved, but Donato pulls the rebound around and by Jarry's leg with
4:23 left in the second.

🚨first NHL assist for Connor Bedard. the full sequence starting with his zone entry pic.twitter.com/JqJMhchiTN — Shayna (@hayyyshayyy) October 11, 2023

Ryan Donato puts home the juicy rebound to give Connor Bedard his first NHL point!#Blackhawks | #NHLFaceoff pic.twitter.com/JbjVPvHVLE — Hockey Daily 365 l NHL
Highlights & News (@HockeyDaily365) October 11, 2023

9:46 p.m.
</item 4>

<item 5>
Wild fire HC Dean Evason, hire John Hynes as replacement (Yardbarker, 2023-11-27T23:45:08+00:00)
Injuries and goaltending have certainly played a factor in their poor play — captain Jared Spurgeon missed the first 13 games of the season, and Filip
Gustavsson’s and Marc-André Fleury’s combined .878 SV% is near the bottom of the league.

They’ve likely been unlucky, too. The Wild have controlled a slim majority of scoring chances and a strong majority of high-danger chances during 5-on-5 play, a
common theme for an organization that’s usually one of the more defensively stout in the league. But the culture around the team is evidently turning sour
quickly, Kirill Kaprizov is on pace for a career-low 26 goals and has a team-worst -10 rating, and most of their depth defensemen have been significant
liabilities. This roster is not all that different from the one that’s finished top-three in the Central Division for three straight seasons, and it’s certainly
one that still has playoff aspirations.

Minnesota has not won since Nov. 7 against the Islanders and is winless in seven straight.
</item 5>

<item 6>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
Obviously, the goalies are good, you got to hit your spot.”

Blackhawks goalie Arvid Söderblom would certainly call Bedard a shooter. Söderblom and Petr Mrazek have faced more shots from Bedard than any NHL goalies this
season. The challenge for them is that Bedard doesn’t just shoot one way. He’s unpredictable.

“When you have that type of shot, quick release, moves his body and shifts angles on the puck, it makes it harder on the goalies,” Söderblom said. “You just saw
the two goals (on Sunday against the Florida Panthers), both were quick releases. He finds that open net. He’s a pure goal scorer. It’s fun to have on the team
and face him every day and see him take steps, too.”

While goalies are trying to figure out Bedard, he’s been putting in the time to do the same with them. For one, he learned to utilize his teammates more.
</item 6>

<item 7>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
“He really likes to pull pucks right into his feet. I really like his mechanics with his hands off his body and whippy stick — but I feel this habit makes it
easier for elite level ‘D’ to get stick on puck or in the lanes to block shots. Finding space and time to let that shot go and get clean looks, I think, will be
an adjustment.”

For goalies, it’s the angle change that gets them.

Moose Jaw Warriors goalie Jackson Unger, whom Bedard scored on last year, said the toe-drag release, in particular, is a challenge.

“He changes the angle so quickly that, as a goalie, you have to adjust to it, but when he does it so fast, it’s easier said than done,” Unger said. “It’s a lot
of different angles he can give you.”
</item 7>

<item 8>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
Bedard wasn’t so reliant on teammates on those goals, either. They were more about the work he’s putting in on the other side of the puck.

“Even in practice, we’ve talked to him about maybe tracking harder and attacking pucks on the forecheck and showing him a couple clips,” Richardson said. “Ten,
12 games in, he’s really figuring things out and realizes — why sit back and let things come to him? Go get it.”

None of this is surprising to anyone involved. Bedard doesn’t show it if he impresses himself. And as grateful as the Blackhawks are to have drafted Bedard,
this is what they expected. This is why teams lined up to take losses last season.

“It’s not the NHL that he was playing in the last few years,” Davidson said, “but the level of performance and how he could control a game and dominate a game
in junior — it indicated he was going to be able to do that at some point in the NHL.
</item 8>

<item 9>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
pic.twitter.com/6TWSCfXUlR — Steven Ellis (@SEllisHockey) October 11, 2023

8:47 p.m. — Noel Acciari and Tyler Johnson collide in the neutral zone, and Johnson is left leaking from the bridge of his nose. Initially Acciari is assessed a
double minor for high-sticking, but after reviewing the play, no penalty was killed. The officials deemed that the stick was not above the shoulders, therefore,
no infraction.

8:46 p.m. — The Blackhawks kill off the Kaiser minor. Pittsburgh managed to get three shots on Mrazek, but could not build on its lead.

8:43 p.m. — Karlsson dances by Cole Guttman at the blue line, walks into the slot and lets one rip, but Mrazek stares it down the whole way, making the glove
stop on the Penguins defenseman.
</item 9>

<item 10>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
“It’s a lot of different angles he can give you.”

Sabres first-round pick Zach Benson, who has played on teams with and against Bedard and skates with him in the summers, says it’s Bedard’s ability to set up
the shot with his agility pre-shot that stands out to him.

“He can move left to right like no one I’ve seen before,” Benson said.

“It’s just trying to get out, face him, and hope it hits ya,” said Scott Ratzlaff, Seattle Thunderbirds goalie and Buffalo Sabres prospect, with a smile. “He
can shoot from anywhere and he’s lethal from anywhere. You’ve just always got to be ready just in case he shoots it. And then he’s got a really good toe drag
release, so it’s watching for that and making sure you’re lined up.”

A number of Chicago Blackhawks over the last few decades liked to put in extra time shooting.
</item 10>

<item 11>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
A number of Chicago Blackhawks over the last few decades liked to put in extra time shooting. Patrick Kane would stay out with the young guys, including Alex
DeBrincat, well after practice to play shooting games. But even they had a limit.

Bedard doesn’t have much of a limit. It’s common for him to be on the ice an hour after practice taking shots from all over the ice. He even got a few other
rookies, especially defenseman Kevin Korchinski, to join him on a regular basis. As the media waits for Bedard at his dressing room stall for interviews, he
shoots and shoots and shoots.

Advertisement

Blackhawks coach Luke Richardson has been around long enough to see that in a few other special players.

“I know Jaromir Jagr did this for a long time,” Richardson said. “Even at the end of his career — and he skated around and he had the weights around the bottom
of his ankles, practiced full practices like that. It’s happened.
</item 11>

<item 12>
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
</item 12>

<item 13>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
If there’s one thing Tim Turk knows, it’s shooting. A self-described “shooting and scoring coach,” Turk has more than two decades of experience working with NHL
stars, national federations and half a dozen NHL teams.

Turk had no idea who Bedard was when he fielded a call from agent Greg Landry of Newport Sports asking him what he was doing tomorrow.

“Tomorrow?” he said. “I’m booked up a year in advance.”

“We have these two players coming in from out west and we want you to see them,” Landry said.

“Listen, I’m booked up,” Turk said again.

“You have to see them,” Landry insisted.

After moving around his schedule, Turk found himself at Gary Roberts’ personal rink in Uxbridge, Ontario.

“Hey guys, I’m Tim Turk,” he said as he stepped into the small locker room.

“My name’s Nate,” said the redhead, extending a hand.

“My name’s Connor,” said the other, standing shorter and extending his.
</item 13>

<item 14>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
ET, 7 p.m. CT in Chicago.

The game is being played at PPG Paints Arena in Pittsburgh, Pa.

MORE: Ranking the NHL's top 50 players for the 2023-24 season

What channel is Blackhawks vs. Penguins on today?

TV Channel (U.S): ESPN

ESPN TV Channel (Canada): Sportsnet, TVA Sports

Sportsnet, TVA Sports Live stream (U.S.): ESPN+, Fubo

ESPN+, Fubo Live stream (Canada): Sportsnet+

ESPN has coverage of the Blackhawks vs. Penguins game on Tuesday evening. The Pittsburgh-Chicago contest is one of three games that the network has on opening
night.

ESPN's "A-team" will be on the call for Bedard's debut, as Sean McDonough (play-by-play), Ray Ferraro (analyst) and Emily Kaplan (reporter) will be the
broadcast team for Blackhawks vs. Penguins.
</item 14>

<item 15>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
“Well who the f— are these guys?” Turk finally asked him.

“Turky, it’s Connor Bedard,” Landry said.

“Who’s Connor Bedard?” Turk asked.

After the second session that same week, Turk didn’t work with Bedard again until a stick manufacturer tried to pitch Bedard, who asked if Turk could be there
when he test-drove the sticks.

By then, Turk knew the Bedard name and came away from another session with another takeaway, picking up on Bedard’s eye contact and ability to change his mind
mid-shot.

“What makes him unique is that he can be selective with it,” Turk said.

When he looks back on that first blind introduction, Turk laughs.

“You know, most, when you’re in a non-pressure, non-stressful situation, you’ll play around with the puck a lot and then you’ll take your shot because I’m
telling them to take their time,” he said.
</item 15>

<item 16>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
What is it, really, about Connor Bedard’s shot — a shot that, though he’s just 18 years old, has for years been talked about as if he has patented it — that
makes it so dangerous and unique?

What’s the nerdy science of it, from his feet up to his knees, hips, hands and head? How does he prep, shape and let it go? What does it look like to goalies,
and to professional shooting coaches, those who’ve taught him — or, more accurately, watched him after he taught himself — and had to stop him? The Athletic
spoke with five NHL shooting and skills coaches, his teammates, past opponents and him to try to take apart, piece by piece, “The Bedard.”

Advertisement

Their intel and stories help frame the NHL’s brightest young star’s signature skill.

If there’s one thing Tim Turk knows, it’s shooting.
</item 16>

<item 17>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
While almost all players point their toes at the net, set the puck at a right angle, load their shot and “drag it in and then snap it off,” Turk says, on a line
of 40 to 50 degrees behind their body or at least level with their heels, Bedard brought the puck in “completely lateral.”

Instead of drawing the puck in at a 45-degree angle, he drew it at 180 degrees “right across to the plane of his spine.” Sometimes it even came in at a negative
angle. It also happened in a smaller space than it does for other shooters. That lateral inward pull was “condensed — it’s compacted.”

Turk says that Vladimir Tarasenko, whom Turk calls one of the NHL’s quickest shooters, takes 18 inches to pull the puck in. Bedard did it all in 12 square
inches — a one-foot box.

Turk’s reaction?
</item 17>

<item 18>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
For one, he learned to utilize his teammates more. He accumulated plenty of shots on net early in the season, but they were often from distance and more
individualistic chances. Then, he scored his first NHL goal on a wraparound and his next three goals off passes from teammates.

Advertisement

“Look, I’m sure he’ll figure out the one-on-one and how to score that way or create chances that way,” Blackhawks general manager Kyle Davidson said. “There is
also an element of working off your teammates. You are in the NHL, so everyone is a pretty good player and you’re able to create using more than just yourself.
I think he’s figured that out.”

Bedard found more success on the Blackhawks’ last road trip. He left Chicago with five goals in 11 games and returned from Florida with nine goals in 13 games,
scoring twice against the Tampa Bay Lightning and again against the Panthers.

Bedard wasn’t so reliant on teammates on those goals, either.
</item 18>

<item 19>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Erik Karlsson, who won his third Norris Trophy last season, was brought in this summer in a trade with the Sharks. It gives the Penguins a talented duo on the
blue line of Kris Letang and Karlsson, although the two likely won't be paired together.

Actually, this is exactly what we’ve been waiting for. pic.twitter.com/0ZJA4YRs6v — Pittsburgh Penguins (@penguins) October 10, 2023

6:30 p.m. — Connor Bedard is in the house for his NHL debut. It's the most anticipated first game for a rookie since Auston Matthews' debut in 2016.

Blackhawks vs. Penguins start time

Date: Tuesday, Oct. 11

Tuesday, Oct. 11 Time: 8 p.m. ET (7 p.m. CT)

The Blackhawks and Penguins are set for puck drop at 8 p.m. ET, 7 p.m. CT in Chicago.
</item 19>

<item 20>
Best NHL prop bets tonight: Artemi Panarin, Cale Makar highlight top parlay picks for Rangers-Red Wings, Devils-Avalanche (Sporting News,
2023-11-07T22:09:00+00:00)
The Rangers head into this matchup with a makeshift lineup thanks to those injuries that is forcing them to adjust. The absences of Fox and Chytil are a big
deal, however, as Panarin loses Fox, who quarterbacks the power play, and Chytil, who centered his line at even strength. Panarin is still all over the ice for
the Blueshirts though and is even seeing 18.8 percent of his shifts start in the offensive zone, a welcome sight after the last two seasons with Gerard Gallant
behind the bench. The Red Wings have allowed the 11th most SOG this season (371) and the fourth most power play opportunities (46). If the Rangers can play with
the man advantage, Panarin should hit this number with ease, but he's enough of a factor at even strength that we like the OVER here anyway.

MORE SUPERDRAFT DFS & FANTASY PROPS: How to play SuperDraft

2.
</item 20>

<item 21>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
“So many players pull the puck in but can’t get the puck to release from under their body. His footwork is so underrated in that aspect. If you watch his front
leg, at times it’s literally in the air at release — most have their back leg in the air at release. When he transfers his weight, he actually clears space for
his hands to get tighter because he’s not afraid to actually lunge into the shot.”

A fourth shooting coach, who hasn’t worked with Bedard and also requested anonymity because he works for another NHL club, expressed a little more hesitancy.

Advertisement

“I’m in the minority I’m sure, but I am very curious to see how well his trademark shooting style works at this level,” the coach said. “He really likes to pull
pucks right into his feet.
</item 21>

<item 22>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Erik Karlsson with the moves 👀#LetsGoPens | #NHLFaceoff pic.twitter.com/GCWVIGnAS2 — Hockey Daily 365 l NHL Highlights & News (@HockeyDaily365) October 11, 2023

8:41 p.m. — Pittsburgh heads to its first power play of the game, as Wyatt Kaiser trips up Malkin in the neutral zone. This will be the first time seeing Erik
Karlsson running the power play for the Penguins, taking Letang's place on the top unit with Crosby, Malkin, Guentzel and Rickard Rakell.

8:36 p.m. — Evgeni Malkin makes a beautiful saucer pass to Jake Guentzel cutting the net, but the Penguins winger could not elevate the puck over the shoulder
of Mrazek. At the other end, Taylor Raddysh took a feed from behind the net, but put it right in the midsection of Jarry.

8:34 p.m.
</item 22>

<item 23>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
Turk’s reaction?

Advertisement

“I was like holy f—,” he said, spelling out the whole profanity, “because the only other person that I know who does it quite like that is No. 34 in Toronto
(Auston Matthews), and he still doesn’t bring it in as lateral as Bedzy does.”

After the stationary shooting, they got into some motion drills.

Every time Turk introduced a new formation and shot type for Bedard, his application was “simplistic, and he made it look easy.”

View this post on Instagram A post shared by Tim Turk Hockey (@timturkhockey)

When it was over, both kids said, “This was fun, thanks coach Turky,” and Turk got in his car and drove home.

The next day, he got another call from Landry asking him what he was doing Thursday because the two boys had asked if they could have him back for another
session.

“Well who the f— are these guys?” Turk finally asked him.
</item 23>

<item 24>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
It's 2-2 with 9:55 left in regulation.

Tie game with less than half the period to go 👀 pic.twitter.com/uqB1Z2Bnol — B/R Open Ice (@BR_OpenIce) October 11, 2023

10:24 p.m. — The Blackhawks can't take advantage of a power play again, dropping to 0 for 4 tonight on the PP. Pittsburgh remains ahead 2-1 with 13:43 left in
the period.

10:20 p.m. — Pittsburgh kills off the Nieto penalty, but seconds after going back to even strength, Letang picks up a cross-checking minor. Chicago goes right
back to the man advantage.

10:19 p.m. — Corey Perry had not just one, but two point-blank chances in front of the Pittsburgh net, but he put the puck right into the midsection of Jarry
both times.

10:17 p.m.
</item 24>

<item 25>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Eagles come to mind after falling 20-14 to the Jets.

Most would agree teams have gotten smarter in their handling of fourth-down situations, going for it when it makes sense, instead of punting almost out of
habit. Making the aggressive play to win can absolutely be the smart play, regardless of results. It’s progress when teams seriously wrestle with these
questions, not just on fourth down, but in all aspects of their strategy.

But when the Eagles tossed a killer interception on third-and-9 from their own 46-yard line while protecting a 14-12 lead against the Jets with two minutes left
in the fourth quarter, a longtime NFL exec reached out with a question: “Have we come too far with coaches wanting to ‘win’ the game instead of sometimes being
more traditional?”

His point: Philadelphia could have run the ball on third-and-9, then punted from around midfield.
</item 25>

<item 26>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
What do the Giants’ and Vikings’ ownerships think?

“The best first year can be that 7-10 season where you show some promise,” a veteran coach with experience on a half-dozen teams said. “The Giants won a bunch
of games early, people were heaping praise on the head coach, people get the expectation of what the quarterback can be. But oftentimes, you know different
internally because you know the house you are living in. You are inside the walls every single day and you know where the roof leaks, where the foundation is
cracked.”

Buffalo managed such a situation well. The Bills surprisingly reached the playoffs in their first season under Sean McDermott, a euphoric moment after a 17-year
playoff drought. They went 6-10 the next year, then began a steady rise behind Josh Allen and a top defense. There isn’t a Josh Allen on the Giants or Vikings.
</item 26>

<item 27>
Best NHL prop bets tonight: Artemi Panarin, Cale Makar highlight top parlay picks for Rangers-Red Wings, Devils-Avalanche (Sporting News,
2023-11-07T22:09:00+00:00)
The winger came firing out of the gate, but the outlook has changed for the Devils in recent days after losing the superstar center Hughes to injury. Hughes
went down after slamming into the boards against the Blues, forcing New Jersey to change things on the fly. The changes have directly impacted Bratt, who was
featured on the top line alongside Hughes. With fellow center Hischier also out with an injury, leaving the Devils fairly weak down the middle and trusting
Michael McLeod to hold down the fort in between Bratt and Tyler Toffoli. As a result, Bratt has been held without an assist in each of the last two games for a
team that's missing a key contributor on offense. And it'll need him to look to score rather than play the role of playmaker. Until the Devils figure things
out, we can't trust this team to do anything positive in the offensive zone.

Win BIG with SuperDraft!
</item 27>

<item 28>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
“My name’s Connor,” said the other, standing shorter and extending his.

“All right, well we’re just going to go out and I’m going to do an evaluation on you and do some shooting and have some fun, and I’ll make suggestions but I’m
not here to change anything,” Turk said, giving the two boys his usual spiel and thinking nothing of it.

That evaluation is what he calls an “NHL protocol observation assessment,” which runs new clients through specific drills that allow him to visualize their
shooting actions from a technical standpoint (he calls each player’s shot “like a fingerprint”).

That starts with Turk throwing some pucks down in the slot and simply asking them to shoot them stationary so he can watch their body formation, hip and
shoulder positions, spine angles and puck preparation and positioning, paying particular attention to where the puck starts in their stance versus where it
finishes.

Advertisement

On that day, Nate (Danielson, the Red Wings’ 2023 No.
</item 28>

<item 29>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Bedard was as advertised in his NHL debut. The Chicago rookie led all players on his club in shots on goal, recording five in his first game on 11 shot
attempts. His 21:29 time on ice was second to only Seth Jones, as Chicago head coach Luke Richardson did not hold the 18-year-old back. He did struggle in the
faceoff dot, winning just two of 13 draws, but it was a strong first impression at the NHL level.

For the Penguins, the third period struggles from last season have seemingly carried over to start this year. Last year, Pittsburgh finished tied for the most
losses after taking a lead into the third period. The crew followed that trend on Tuesday night, letting a 2-1 lead to start the final frame slip away.

Bedard and the Blackhawks are back in action on national TV tomorrow, as Chicago heads to Boston for a Wednesday night date with the Bruins.

MORE: Watch Blackhawks vs.
</item 29>

<item 30>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
— If it feels like Sidney Crosby, Kris Letang and Evgeni Malkin have been in Pittsburgh forever, that's because it had. The trio are set to surpass Yankees
legend Derek Jeter, Mariano Rivera and Jorge Posada as the longest-tenured trio of teammates in North American sports history.

Ready for the Big Three to take the ice for their 18th season together.



Sidney Crosby, Evgeni Malkin and Kris Letang are set to surpass the New York Yankees’ Derek Jeter, Mariano Rivera and Jorge Posada as the longest-tenured trio
of teammates in NHL, MLB, NBA and NFL history. pic.twitter.com/bvcWZOw7kO — Pens Inside Scoop (@PensInsideScoop) October 10, 2023

6:45 p.m. — All the buzz has been about Bedard leading up the matchup, but there's a new Penguin on the roster.
</item 30>

<item 31>
Wild fire HC Dean Evason, hire John Hynes as replacement (Yardbarker, 2023-11-27T23:45:08+00:00)
The Wild will certainly get a boost in the standings once Fleury and Gustavsson improve their play between the pipes, a likely scenario given their stellar
performance last season. However, they again have the misfortune of being in quite a competitive division. The Avalanche and Stars occupy first and second place
as expected powerhouses, while the Blues, Predators and Coyotes all sit at or above the .500 mark and, especially in Nashville’s case, have posted decent
underlying numbers.

Hynes’ main job is simply to restore confidence in his group. This roster has the ability to play better — especially Kaprizov, who, despite the okay point
production, has looked like a complete non-factor on some nights. The team also hopes a significant change behind the bench can boost their league-worst penalty
kill, which is operating at just 66.7%. Penalty killing was an area of strength for Nashville last season, who finished tied for fourth in the NHL with an 82.6%
success rate.
</item 31>

<item 32>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
A strong showing so far from Bedard, who has not shied away from putting the puck on net. He had four shot attempts in the opening frame, with two on net. The
Blackhawks out-shot the Penguins 17-13, but Pittsburgh holds the lead.

8:51 p.m. — An excellent shift by Bedard nearly results in his first goal. Initially, Bedard shows off his elite release by zipping a shot from long-range, but
it's turned aside by Jarry. Later in the shift, the rookie gets two whacks at a loose puck in front of the crease, but he could not beat the Penguins
goaltender.

Bedard shows off the release, Jarry with the save pic.twitter.com/BKLDkQdpwD — Hockey Realm (@hockey_realm) October 11, 2023

Connor Bedard with his first good scoring chance.
</item 32>

<item 33>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
You just never how quickly.

“It’s a big adjustment, especially when you’re playing against men and being focused on by the other team every single night. I’m excited for him, but I don’t
necessarily feel like it’s a huge surprise how quickly he’s started to really find his groove at the NHL level. But it’s exciting to watch.”

(Top photo: Ethan Miller / Getty Images)
</item 33>

<item 34>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
— GOAL! Perry finds Foligno for the empty net goal. The veteran line gave the Blackhawks the lead, and then the unit ices the game with 1:27 to go.

10:47 p.m. — Penguins head coach Mike Sullivan pulls Jarry for the extra attacker with over two minutes to go.

Blackhawks 3, Penguins 2

10:40 p.m. — GOAL! Chicago takes its first lead of the game thanks to Jason Dickinson. Nick Foligno drops a pass on a zone entry to Perry, who tries to get a
shot on net, but it deflects to the middle and Dickinson snaps it home. The Penguins, who struggled with third period leads last year, have given up three
unanswered and find themselves down one with 4:33 to go.
</item 34>

<item 35>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
However, the Blackhawks are challenging the play for offside. Marcus Pettersson had to reach for the puck along the blue line and it may have come out of the
zone.

9:27 p.m. — Jarry keeps the shutout going with two real strong saves on Johnson. A shot from the point was tipped by an unmanned Johnson at the top of the
crease. When that didn't go, he got a second whack at the loose puck, but Jarry stuck out the leg to make the stop.

9:23 p.m. — Reilly Smith, who was traded to the Penguins this offseason from the Golden Knights, is denied by the glove of Mrazek off the rush. Smith had a puck
trickle to him on the right side, but he shot it right into the mitt of the Blackhawks goaltender.
</item 35>

<item 36>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
First game, first point, first win.

Connor Bedard's debut did not disappoint on Tuesday, as the Chicago rookie helped the Blackhawks to a 4-2 win over the Penguins on opening night.

The Blackhawks rallied from a 2-0 deficit, scoring four unanswered goals to pick up the victory in Pittsburgh.

Bryan Rust opened the scoring for the Penguins in the first period, and a Sidney Crosby goal in the second doubled the Pittsburgh lead. However, Bedard helped
set up a Ryan Donato goal in the middle frame to get the Blackhawks on the board, picking up his first NHL point in the process.

In the third period, Cole Guttman potted the equalizer for Chicago early in the frame. With less than five minutes left in regulation, Jason Dickinson fired
home a shot from the slot that gave Chicago its first lead of the night. A Nick Foligno empty net goal sealed the deal for the Blackhawks.

Bedard was as advertised in his NHL debut.
</item 36>

<item 37>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Most of Chicago's shot attempts have been from the outside, making it easy on Tristan Jarry.

8:19 p.m. — It was an uneventful first shift for Bedard, as the Penguins controlled most of the play in the Blackhawks' zone.

8:17 p.m. — Bedard and Crosby square up for the opening face off, and Bedard's debut is underway!

Sidney Crosby 🆚 Connor Bedard on the draw to start this one off.



What a moment. pic.twitter.com/4BPboh8jdp — Sportsnet (@Sportsnet) October 11, 2023

Pregame

7:58 p.m. — Here is how the two sides are lining up for the season opener.

Almost time for hockey!
</item 37>

<item 38>
Wild fire HC Dean Evason, hire John Hynes as replacement (Yardbarker, 2023-11-27T23:45:08+00:00)
The 59-year-old Evason began his coaching career with the WHL’s Calgary Hitmen as an assistant in 1998-99 after finishing out his playing career in Germany,
working his way up the junior hockey ranks over the next handful of seasons. His first NHL job came courtesy of an assistant role with the Capitals immediately
after the 2004-05 lockout, coaching Alex Ovechkin in his first seven NHL seasons.

After departing Washington in 2012, Evason spent the next several seasons working in the Predators organization as the head coach of their AHL affiliate, the
Milwaukee Admirals. There, he helped guide more than a few future NHL stalwarts — namely Mattias Ekholm, Ryan Ellis, Filip Forsberg, Calle Järnkrok, Viktor
Arvidsson, and Kevin Fiala, among many others. After joining the Wild, he earned a promotion to head coach within two seasons when the Wild fired Bruce Boudreau
late in the 2019-20 campaign.
</item 38>

<item 39>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
It’s happened. That’s their life. They love it so much and they have to be out there. That’s where they feel comfortable and don’t get tired. Hopefully, they go
home and have a nap in the afternoon and not watch ‘Young and the Restless.’ Take it easy and get ready for the next day. It does add up when you put the hours
of the week in.”

Bedard has downplayed his lengthy post-practice sessions. To him, it’s not like he has weights on his ankles. He’s just shooting, nothing too strenuous.

For someone who shoots as much as Bedard does, you’d think he would gladly accept being called a shooter. He doesn’t.

“I say it a lot: I don’t feel like I’m a shooter,” he said. “I’m just trying to make the right play. If the shot’s there, I’ll take it. Obviously, the goalies
are good, you got to hit your spot.”
</item 39>

<item 40>
Best NHL prop bets tonight: Artemi Panarin, Cale Makar highlight top parlay picks for Rangers-Red Wings, Devils-Avalanche (Sporting News,
2023-11-07T22:09:00+00:00)
Tuesday night's NHL national games feature an Original Six matchup at Madison Square Garden in addition to a battle between the team that left and the team that
took its place. The Rangers and Red Wings will face off at the world's most famous arena as both squads have jumped out to hot starts in the new season. Dylan
Larkin is a game-time decision for the Motor City while injuries to the Blueshirts' Adam Fox, Filip Chytil and Igor Shesterkin are making sure some of this
matchup's biggest stars will not be watching in uniform. Regardless, there is still plenty of star power on Broadway in what should feature plenty of offense.

In the late game, the Devils return to Colorado -- the place they left in order to move to New Jersey -- for a showdown with the Avalanche. Again, injuries are
a big part of the storyline here, thanks to Jack Hughes and Nico Hischier out until further notice.
</item 40>

<item 41>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
10:17 p.m. — The Blackhawks are going to their third power play of the night as Matt Nieto is called for hooking just 2:28 into the third.

10:14 p.m. — The third period is a go from Pittsburgh with the Penguins holding onto a one-goal lead.

End of the second period: Penguins 2, Blackhawks 1

9:56 p.m. — Both teams get on the board in the middle frame, but it's the Penguins that remain ahead going into the final period. Bedard looks to be improving
every shift and he picks up his first NHL point on the Donato goal.

9:54 p.m. — An awful line change by the Blackhawks allows Malkin to send Smith on a breakaway, but Mrazek comes up with the stop.

Penguins 2, Blackhawks 1

9:47 p.m. — GOAL!
</item 41>

<item 42>
Best NHL prop bets tonight: Artemi Panarin, Cale Makar highlight top parlay picks for Rangers-Red Wings, Devils-Avalanche (Sporting News,
2023-11-07T22:09:00+00:00)
Win BIG with SuperDraft! Get a free $10 deposit when you use promo code "TSN"!

4. Cale Makar, D, Avalanche vs. Devils — OVER 2.5 shots on goal

Over this number in each of the last two, fans will want to see Makar shoot the puck a little more after going under in five of the previous six before his
recent hot streak. Facing a Devils team that is reeling thanks to injuries should help Makar's cause with Colorado able to control the play in the Mile High
City. He's the team's top defenseman and a key piece to their power play. Barring something unforeseen, Makar will have plenty of opportunities to find three
shots before the 60 minutes on the clock run out. And with 5.9 shot attempts per game, it's only a matter of time before they start finding their way on goal.
</item 42>

<item 43>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
📺: ESPN, ESPN+ pic.twitter.com/Qsk9Jgfp1c — Pittsburgh Penguins (@penguins) October 10, 2023

#Blackhawks Opening Night lineup vs. Penguins:

Hall-Bedard-Donato

T. Johnson-Reichel-Raddysh

Katchouk-Guttman-Athanasiou

Perry-Dickinson-Foligno



Vlasic-Jones

Korchinski-Murphy

Tinordi-Kaiser



Mrazek

Söderblom



Extras: Entwistle, R. Johnson, Zaitsev — Charlie Roumeliotis (@CRoumeliotis) October 10, 2023

7:50 p.m. — Bedard isn't the only rookie making their debut tonight. Blackhawks defenseman Kevin Korchinski is playing in his first NHL game tonight. Korchinski
was the No.
</item 43>

<item 44>
Best NHL prop bets tonight: Artemi Panarin, Cale Makar highlight top parlay picks for Rangers-Red Wings, Devils-Avalanche (Sporting News,
2023-11-07T22:09:00+00:00)
Daniel Sprong, RW, Red Wings @ Rangers — OVER 2.5 shots on goal

Despite not being featured in the top six, Sprong is holding down the fort on the third line, averaging five shot attempts per game through the first 12. He's
hit the over in five straight, with 18 SOG compared to just eight combined for his two linemates. Sprong does see some work on the second power play unit, but
is clearly willing to fire a lot of pucks at the net with his shoot-first mentality on the third line. With the Rangers still figuring out how to deal with the
loss of Fox, there should be some opportunities there for Sprong to find at least three shots tonight.

3. Jesper Bratt, LW, Devils @ Avalanche — UNDER 0.5 assists

Bratt comes into Tuesday night's action with seven goals and 11 assists in 11 games.
</item 44>

<item 45>
Best NHL prop bets tonight: Artemi Panarin, Cale Makar highlight top parlay picks for Rangers-Red Wings, Devils-Avalanche (Sporting News,
2023-11-07T22:09:00+00:00)
Users don't necessarily have to parlay all four picks together, though. Instead, you could make separate two-legged parlays to increase your win probability or
attempt to hit it big if all four picks come through.

Win BIG with SuperDraft! Get a free $10 deposit when you use promo code "TSN"!

Best NHL prop bets today: SuperDraft player prop picks for Wednesday

*10x potential payout if users parlay all four correct picks

1. Artemi Panarin, LW, Rangers vs. Red Wings — OVER 3 shots on goal

Panarin has registered at least three shots on goal in nine of 11 games this season, going over three in six of those contests. The winger has been up to his
usual antics in the new season, but is also seeing some extra ice time under new head coach Peter Laviolette.
</item 45>

<item 46>
Best NHL prop bets tonight: Artemi Panarin, Cale Makar highlight top parlay picks for Rangers-Red Wings, Devils-Avalanche (Sporting News,
2023-11-07T22:09:00+00:00)
But just because injuries might take some of the juice out of these games doesn't mean that SuperDraft isn't giving us plenty of reasons to care. There are some
snazzy looking props out there for us to make our bottom line look at lot better than it did earlier this morning.

SuperDraft users can win 3X the amount wagered if their two-legged player prop parlay hits. If all four of the props below hit, users will win 10x their entry.
In other words, a $20 entry fee will yield a $200 payout. the more legs you add to your player prop parlay, the larger your potential payout becomes, but as the
long odds indicate, completing a clean sweep is challenging.

Below, we'll break down four of our favorite player props for Tuesday night's NHL slate. Users don't necessarily have to parlay all four picks together, though.
</item 46>

<item 47>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
“To me, when he takes a shot, it looks like he just bends down, picks it up with his hand and places it where he wants to.

“He believes that ‘Hey, f— it, the puck is only two and a half inches wide, I can put it wherever I want.'”

Today, Turk would take Bedard’s shot against anyone’s.

Advertisement

“On a shot release basis only, if I had to bet on who could get the puck off the quickest, with the most deception, with optimal speed, power and accuracy based
on a starting point to a finishing point, I’m picking Connor Bedard over Auston Matthews,” Turk said. “And I’m not taking anything away from Auston. It’s just a
little bit different because one’s a righty, one’s a lefty and one’s got a little bit of a higher-angle pull-in change.”

If there’s one thing Nick Quinn wants people to know about “The Bedard,” it’s that it isn’t just some natural gift.
</item 47>

<item 48>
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
</item 48>

<item 49>
Blackhawks vs. Penguins live score, updates, highlights from Connor Bedard's NHL debut (Sporting News, 2023-10-10T22:30:03+00:00)
Rust gets the Penguins their first of the season 🚨 pic.twitter.com/RKNyaJT0LD — B/R Open Ice (@BR_OpenIce) October 11, 2023

8:28 p.m. — It's a strong showing from the top PP unit for the Blackhawks, but Bedard and Co. can't capitalize on the man advantage. Chicago had four shots on
goal, including a Bedard one-timer that was stopped by the pad of Mrazek.

8:26 p.m. — Penguins forward Lars Eller is called for goalie interference, as he clips the leg of Petr Mrazek in the crease. The Blackhawks head to the first
power play of the game about five minutes into the period.

8:23 p.m. — Through the first four minutes, it's been a back-and-forth affair. Neither team have been able to sustain much pressure. Most of Chicago's shot
attempts have been from the outside, making it easy on Tristan Jarry.
</item 49>

<item 50>
He’s Hockey’s Brightest Young Star. This Is What Makes His Shot So Special. (The New York Times, 2023-11-17T21:47:19+00:00)
“I can tell you firsthand it didn’t happen by accident. Connor’s worked on this since he was little,” said Quinn, an NHL skills coach who has worked with Bedard
each summer for several years.

If there’s another, it’s how hard Bedard’s shot is to defend because he doesn’t show you he’s preparing for it.

“As replicated in so many other areas of Connor’s game, it’s the deception and elite multi-tasking that catches opponents off guard,” Quinn said. “Connor’s
ability to create deception and change the shot angle at top speed is like very few I’ve ever seen. The multi-tasking involved with attempting these shots at
top speed is far beyond most player’s capabilities.”

Another shooting coach, who requested anonymity for this story because he works for another NHL club, pointed to Bedard’s hands and legs.

“What’s really interesting is how high and left he can get his top hand,” the coach said.
</item 50>
=== END ITEM id=5f8198847f21fd2f ===
