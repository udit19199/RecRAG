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

=== ITEM id=eafb76727767b72e ===
Gold sentences and facts:
Sentence 0: Under American Todd Boehly’s co-ownership, expanding Chelsea’s profile and reach in the U.S. would make sense, especially with USWNT internationals Catarina Macario and Mia Fishel playing their club football there — and CBS Sports holding WSL rights.
  Fact 0.0: Todd Boehly is American.
  Fact 0.1: Todd Boehly is a co-owner of Chelsea.
  Fact 0.2: Expanding Chelsea's profile and reach in the U.S. would make sense under Todd Boehly's co-ownership.
  Fact 0.3: Catarina Macario is a USWNT international.
  Fact 0.4: Mia Fishel is a USWNT international.
  Fact 0.5: Catarina Macario plays her club football in the U.S.
  Fact 0.6: Mia Fishel plays her club football in the U.S.
  Fact 0.7: CBS Sports holds WSL rights.
Sentence 1: It was 24 September, Chelsea’s second home Premier League defeat on the spin after the one against Nottingham Forest and they were booed off again.
  Fact 1.0: The date was 24 September.
  Fact 1.1: Chelsea suffered a home Premier League defeat on 24 September.
  Fact 1.2: The 24 September defeat was Chelsea's second home Premier League defeat in a row.
  Fact 1.3: Chelsea's home Premier League defeat before the 24 September defeat was against Nottingham Forest.
  Fact 1.4: Chelsea were booed off again after the 24 September defeat.
Sentence 2: Late checks will be made on the fitness of Reece James, Axel Disasi and Nicolas Jackson, while Benoit Badiashile could return from a long-term injury.
  Fact 2.0: Late fitness checks will be made on Reece James.
  Fact 2.1: Late fitness checks will be made on Axel Disasi.
  Fact 2.2: Late fitness checks will be made on Nicolas Jackson.
  Fact 2.3: Benoit Badiashile could return from a long-term injury.

Retrieved items:
<item 1>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
It wasn’t wrong, he said, to favorably cover a politician who shared Falun Gong’s conservative values and whose goals aligned with their own.

“If someone comes along now who can help to halt the downward spiral that the world is in, then he is truly someone extraordinary!” Li said. “He would in effect
be helping us! Wouldn’t he be helping us to save people?”

The Epoch Times also employed a tactic more often associated with fake news content farms and scammers than news organizations, creating a network of inspiring
and cute-content pages and fake accounts to inflate The Epoch Times' reach.

In 2019, following reporting by NBC News, Facebook found that The Epoch Times had “leveraged foreign actors posing as Americans to push political content” and
banned it from future advertising, citing a violation of policies, including trying to circumvent review systems.
</item 1>

<item 2>
Nike misses revenue expectations for the first time in two years, beats on earnings and gross margin (Cnbc | World Business News Leader,
2023-09-28T20:31:00+00:00)
Following a sluggish July, retail sales picked up during the month of August to rise 4.6% compared to the prior year, beating expectations of a 3% growth
forecast by Reuters.

"We feel good about the market there and our position," said CEO John Donahoe, adding he's traveled to China twice in the last four months. "Frankly, a couple
things stand out. One, sport is back in China, you can just feel it, and that gives us great confidence about the future and the Chinese consumer in our
segment, regardless of the macroeconomic outlook there."

Nike saw sales jumps in every region besides North America, its largest market by revenue. Sales in North America fell 2% from the year-ago period to $5.42
billion, just above the $5.39 billion analysts had expected, according to StreetAccount.

In Europe, the Middle East and Africa, sales were up 8% at $3.61 billion.
</item 2>

<item 3>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
Finally you get to manage the everyday metrics on which you will be judged; team, results, style, energy, messaging. Win things, improve players, create a
coherent and happy internal culture: but do it during an unceasing takeover circus while star players sulk and brief against you, while the ghost of Hamlet’s
father still skulks in the eaves. This felt like the end of one thing, perhaps even the beginning of the end of something else.
</item 3>

<item 4>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
investors from funding Chinese founders in their backyard, three founders said. Local investors are now shunning Chinese “links,” of which definition is ever
evolving and broadening, at all costs to avoid geopolitical risks.

“If you speak like a local, know how to pitch like a confident Silicon Valley founder, have not taken any money from Chinese VCs, have all your staff in the
U.S., have generated good traction in the local market, and are working on getting a green card, you might get a chance to raise local money,” said a Chinese
founder based in San Francisco. “Don’t even think about it if you still run your R&D out of China.”

This financing gap presents an opportunity for the USD fund managers who are hunting beyond China’s borders. “It’s just a lot easier to raise their first round
from China’s USD funds,” said a former investor at one of China’s top VC firms. “In some sense, the entrepreneurs are taking these investors on an international
expedition.”

VC activity with U.S.
</item 4>

<item 5>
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
</item 5>

<item 6>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
In the runup to the 2020 election, a small news organization saw an opportunity.

The Epoch Times directed millions of dollars in advertising toward supporting President Donald Trump’s campaign and published dozens of articles parroting his
lies about the election — resulting in huge growth to its audience and its coffers.

The strategy garnered criticism from fact-checking groups and got it banned from advertising on Facebook, but it ultimately paid off — putting the once-fringe
newspaper on a path that perhaps only its leader, who claims to have supernatural powers, could have foreseen.

Today, The Epoch Times is one of the country’s most successful and influential conservative news organizations. It’s powered by Falun Gong, a religious group
persecuted in China, which launched The Epoch Times as a free propaganda newsletter more than two decades ago to oppose the Chinese Communist Party.

Funded through aggressive online and real-world marketing campaigns and big-money conservative donors, The Epoch Times now boasts to be the country’s
fourth-largest newspaper by subscriber count.
</item 6>

<item 7>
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
</item 7>

<item 8>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
Klopp has lost one of his 17 encounters with Everton, Liverpool one of the past 23 Premier League meetings at Anfield and one of the past 25 league derbies home
or away.

Liverpool’s defensive concerns, heightened by the loss of Andy Robertson for up to three months with a shoulder injury, are offset by the visitors’ troubles in
front of goal. A 3-0 defeat of Bournemouth last time out was only the eighth time Everton have scored more than once in a Premier League match in the past 12
months. The overall improvement in Everton’s performance, however, coupled with three wins in the past four games, raises Sean Dyche hopes of capitalising on
any post-international fatigue in the opposition ranks. Klopp’s compliments towards Dyche and his local rivals were of the back-handed nature.

“Everton are in a good moment,” he said.
</item 8>

<item 9>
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
</item 9>

<item 10>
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
</item 10>

<item 11>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
Manchester United's domestic form has certainly shown signs of improvement in recent weeks, but that's far from the case in Europe.

Erik ten Hag's side have once again dropped points from a winning position as they drew 3-3 with Galatasaray in the Champions League, a damaging result in their
bid to reach the last 16.

4 United were once again the victims of their own demise Credit: Getty

Goals from Alejandro Garnacho and Bruno Fernandes fired them into a two-goal lead within 18 minutes before Chelsea loanee Hakim Ziyech struck back.

Scott McTominay scored what he thought would have been a crucial third shortly after the break but United failed to hold on.

Another free-kick from Ziyech caught Andre Onana off guard once again and a strong strike from Kerem Akturkoglu levelled the scoring.
</item 11>

<item 12>
Pochettino looks past James mistake and stakes future on his ‘Chelsea DNA’ (The Guardian, 2023-10-20T21:30:28+00:00)
For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our
Privacy Policy . We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

“It’s how you are and about your character,” Pochettino said. “He feels football. I am 51 and still sometimes I feel that decisions are no good or unfair. You
are competitive. Like with Mikel or myself or other coaches that played football, in our minds, we still believe we can play. Still, we have the animal
instinct. We cannot be thinkers.”

For Pochettino, it must be about channeling the emotion in the right way and not suppressing it. More broadly, he is in a better place after the wins at Fulham
and Burnley, which followed the Carabao Cup victory over Brighton on the day that James was charged.
</item 12>

<item 13>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
They soon realized that China had entered a new era, where the regulatory hurdles for running a startup have significantly heightened.

The year 2022 saw just $14.5 billion invested in Chinese companies by U.S.-headquartered VCs, compared to $45.4 billion the year before.

To launch an AI service in China, for example, a company needs to navigate a multitude of complications, which can include obtaining a license for its large
language model, seeking regulatory approval for its algorithms and implementing a costly censorship mechanism to comply with censorship requirements.

“You need to pick sides. You either focus on China or go overseas, otherwise, you end up doing double the workload but with a lot less funding secured from the
last two years,” said one of the five China-based VCs we interviewed for the story. We also spoke to six diaspora Chinese entrepreneurs. Due to the sensitivity
of the topic, all of them have asked to remain anonymous.

Some ambitious, well-funded AI startups want to target both sides.
</item 13>

<item 14>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
5 Joel and Avram Glazer put the Red Devils up for sale in November 2022 Credit: AFP

5 United supporters are desperate to see the Glazers depart Old Trafford Credit: Twitter

The fact the Glazers will remain in situ has not gone down well with supporters, but this is seen as the first step to Ratcliffe eventually removing the
Americans and taking overall control.

The exact timescale as to when that happens remains vague and how much it will cost Ratcliffe overall could depend on United’s sporting and commercial success
in the coming seasons.

Thursday’s board meeting was pre-arranged and while it is expected that Ratcliffe’s proposal will discussed in detail, sources close to United have indicated to
talkSPORT that it is far from guaranteed it will be put to a vote with several details still to be thrashed out.
</item 14>

<item 15>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
England and Chelsea captain Millie Bright was “devastated,” and most players were understandably sad — many of whom owe their career progression to Hayes — but
know they still have a job to do this season.

“It’s been a bit of a whirlwind. As a player and a person, I was devastated. I’ve been here nine years under Emma and the things I’ve learned,” Bright said.
“She’s a mentor, a coach, a friend, a life coach. It’s more than just football playing under her.”

Bright credits Hayes for her on and off-field guidance. (Photo by Marc Atkins, Getty Images)

Hayes’ American assistant Denise Reddy, born in New Jersey, is likely to follow her across the pond. The former United States Under-20 coach has remained
faithful to her friend of 20 years and voluntarily quit her job as assistant at Chicago Red Stars in 2010 when Hayes was fired as head coach. Chelsea’s general
manager Paul Green will stay at the club.
</item 15>

<item 16>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Soccer’s planned combined headquarters and national training facility in Georgia. As of yet, there’s no targeted date set for the move.

Hayes, too, will benefit in ways other than compensation and prestige. She spoke to reporters about looking forward to spending more time with her five-year-old
son, Harry. She has never been to one of his sports days, picked him up from school or taken him to an after-school club and she wants to do that.

The main visible wrinkle in the process was Chelsea’s surprise move of announcing Hayes’ departure on Saturday, Nov. 4. With the contract not yet finalized and
U.S. Soccer board approval still needed, Chelsea issued their statement at 11 a.m. ET in the U.S. in which it noted she would leave at the end of the season “to
pursue a new opportunity outside of the WSL and club football.” The club feared that the news was starting to leak and wanted to share the news on its own.
</item 16>

<item 17>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
London derbies are always full of venom and vigor, but the opening 45 minutes of Tottenham vs. Chelsea on Monday produced one of the greatest train wrecks in
the history of the English top flight.

With repeated refereeing blunders one of the main talking points of the season thus far, a half full of VAR checks and highly scrutinized decisions caused
absolute chaos on the Tottenham Hotspur Stadium pitch.

All told, one red card and four yellow cards were produced by Michael Oliver with help from VAR official John Brooks, while Chelsea saw goals ruled out on an
incredible four separate occasions. It resulted in an incredible 12 minutes of stoppage time, and while many of the decisions were widely analysed as correct,
the lengthy review processes were criticised just as much as the eventual results.

The first half would end level at 1-1, with Tottenham reduced to 10 men, and Premier League fans had plenty to talk about with friends, fans, and coworkers.
</item 17>

<item 18>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
This was a move mainly influenced by the fact Raine had managed to broker a deal with Todd Boehly to commit to invest £4.5bn to take control of Chelsea, giving
the Glazers grand ideas they could rake in as much as DOUBLE for a global sporting institution like United.

After several rounds of bidding, it quickly became clear the race for United was a straight shootout between Oldham-born Ratcliffe, who had previously offered
£4bn to buy Chelsea, and Qatari Sheikh Jassim bin Al Thani, who also professed to being a lifelong Red Devils fan and set up the ’92 Foundation’ in tribute to
the famous class of ’92 of David Beckham and company.
</item 18>

<item 19>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
The October 1 matchup between the Chiefs and the Jets drew 27 million viewers. And became the most-watched Sunday TV show since the last Super Bowl! And the
last Super Bowl had an actual concert by Rihanna.

Revealed: The Dark Side Of Pat McAfee & Why Rob Gronkowski Is In The Firing Line

Kaepernick, who? Deflategate, what? In the media frenzy surrounding the two lovebirds, other issues get thrown out of the window. How can fans forget that the
NFL is also organizing games outside the American borders with a view to garnering international appeal? The NFL has scheduled 5 games abroad this season. It is
also addressing the concussion controversies. It recently added both new concussion rules and a new $100 million initiative called “Play Smart, Play Safe,” to
make the sport safer for players. And all the effort is showing.
</item 19>

<item 20>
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
</item 20>

<item 21>
Tottenham’s Unbeaten Run Ends With 4-1 Home Loss to Chelsea (Sport Grill, 2023-11-06T22:18:35+00:00)
That chance proved to be an early warning which Chelsea failed to heed as Sarr flicked on a sixth-minute diagonal pass for Kulusevski, who calmly rifled into
the near-right corner to put Tottenham back top of the table at that point.

Pedro Porro almost doubled Spurs’ lead a minute later as he rifled upon goal from Kulusevski’s pullback pass of Brennan Johnson’s cross, yet Sanchez was able to
make a comfortable save.

Chelsea’s first chance eventually came in the 11th minute as Jackson forced a save from Guglielmo Vicario, before Son briefly extended the hosts lead two
minutes later with a tap-in but he was ruled offside via his right shoulder position.

Tottenham soon afterwards began to lose their composure and Romero was lucky not to be sent off in the 21st minute, after he retaliated with a kick on Levi
Colwill following an initial shove on the Argentinean.
</item 21>

<item 22>
Arteta reveals Pochettino influence on his career | Poch: He is family (Sky Sports, 2023-10-20T21:30:00+00:00)
Havertz will command particular focus after his early struggles at Arsenal. With just one goal in 12 appearances for the club there are questions about his form
and role.

Please use Chrome browser for a more accessible video player Ahead of Kai Havertz's return to Stamford Bridge, Sam Blitz takes a forensic look at his tactical
role at Arsenal

Armando Broja will miss Chelsea's game against Arsenal due to "irritation" in his knee. Late checks will be made on the fitness of Reece James, Axel Disasi and
Nicolas Jackson, while Benoit Badiashile could return from a long-term injury.

Enzo Fernandez and Moises Caicedo should be available despite travelling to South America during the international break.

Ben Chilwell, Carney Chukwuemeka, Christopher Nkunku, Romeo Lavia, Wesley Fofana and Trevoh Chalobah remain unavailable.

Arsenal will make a late call on the fitness of Bukayo Saka, William Saliba and Leandro Trossard.
</item 22>

<item 23>
Chelsea and England star Cole Palmer: ‘The most annoying thing about moving down south? The traffic’ (The Independent - Sports, 2023-11-15T22:32:05+00:00)
“Yeah, I would be,” he said.

He is not daunted by the last penalty he missed, as a substitute in the shootout when City lost the 2019 FA Youth Cup final to Liverpool. He can only remember
failing from 12 yards on one other occasion, “when I was dead, dead young versus [Manchester] United,” and a willingness to take responsibility is similarly
apparent in open play. “I think I am a player who always wants the ball, anywhere, to try and help the team get out of a difficult situation or create a
chance,” he said.

If he has created an opportunity for himself with his country because of his excellence at Stamford Bridge, it had not formed part of his thinking. “I wasn’t
even thinking of an England call-up when I first went to Chelsea,” he said.

Nor, indeed, was it on his agenda as a boy, when his mother banned him from playing in the garden. “I was always breaking her pipes,” he recalled.
</item 23>

<item 24>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Some inside the club believe Murtough will either be moved sideways or follow Arnold through the exit door. Ratcliffe might have signalled his assessment of him
when, during a March tour of the club, he questioned the signing of a 30-year-old Casemiro on a four‑year deal worth about £350,000 a week. Murtough, whose
football department has a transfer veto, and Ten Hag, who has the same, were responsible for the Brazilian’s signing. The word is that Murtough, present when
Ratcliffe raised this, was hardly impressed. Particularly as Nice, the French club owned by Ratcliffe, recruited Aaron Ramsey, Kasper Schmeichel and Ross
Barkley as part of the nine signings in the same summer Casemiro joined United. Schmeichel was 35 and signed a three-year contract in a £1m transfer from
Leicester; Ramsey, then 31, and Barkley, then 28, came on frees and were given one-year deals.
</item 24>

<item 25>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
GO DEEPER Behind the AI magic that lets Amazon's Prime Vision show the NFL like never before

• Buffalo Bills: Are the defensive injuries too much to overcome?

What I think: The rest of the conference is the key variable. The Bills are diminished. They have imperfections. But Buffalo already defeated the Dolphins. The
other AFC teams aren’t exactly peaking. Kansas City and Cincinnati appear easier to defend this season than in the recent past. We’ll see how well the Dolphins
hold up. This can still be Buffalo’s season.

Exec comment: “Matt Milano and Tre’Davious White, those are huge injuries for that football team. The Bills are not as dominant as they felt going into it with
so many injuries on defense. But the division they are in, they will still be able to slug it out and get to where they need to go. Nobody has really emerged in
the AFC to unseat these teams at the top.”
</item 25>

<item 26>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
Mohamed Salah has scored or assisted in 14 consecutive Premier League matches and Liverpool could emulate their predecessors from 1980-81 by scoring three or
more goals in the opening four home league games. Stopping goals has been the problem, with Liverpool conceding first and cheaply on occasions. Klopp insists he
has not built another formidable attack at the expense of a resilient defence; it is just another step Liverpool have to make.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply.
</item 26>

<item 27>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
Even if you’re not playing well, if the team is not playing well, or you’re not playing to the standards you expect, you still have to win – so find a way to
win, be pragmatic.”

United have been so of late, claiming victories over Sheffield United, Brentford and FC Copenhagen in their last three matches. But Ten Hag’s “depends on the
opposition” and “how good is the team around him” comments sound like hints. In contrast to Inter’s Simone Inzaghi, the United manager may harbour doubts about
deploying Onana high up the pitch against City.

The Dutchman is still building his team and may be wary of the uneven form of United’s new keeper. Bought for £47.2m, Onana arrived on a ticket of being a
high-grade shot-stopper, technically impressive too with the ball at his feet. But until impressing against Brentford and Copenhagen, Onana had bombed, costing
United goals and points.
</item 27>

<item 28>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
With that, one has to wait and watch who serves as the best fit.

ADVERTISEMENT Article continues below this ad

With the facts broken down, it is a matter of time that the teams narrow down their best options. MLB world will welcome 2024 with high expectations. With new
management, the fans expect teams to come back with great vigor and ferocity.

Watch This Story: Every MLB Team That Has Never Won a World Series
</item 28>

<item 29>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Newcastle failed to clear as the ball ricocheted around their box before Olivier Giroud found Pulisic to poke in a shot. The American had been a target for
Newcastle last January; how they must now regret the fact he joined Milan in the summer.

Then, with 11 minutes remaining, Rafael Leao sprinted clear and shot against the post. If this had threatened to be the derby of the depleted, Milan had Leao
back for the first time in a month. Newcastle had Callum Wilson able to start, but their goal came from a less regular source, with a thunderbolt from
Joelinton.

Joelinton thumped home Newcastle’s goal (Reuters)

One of the great success stories of Howe’s reign, the misfit forward who was reinvented as a talismanic midfielder gave Newcastle a deserved lead. Joelinton’s
rasping, rising shot from the edge of the box flew past Mike Maignan. He had taken Miguel Almiron’s pass and teed himself up.
</item 29>

<item 30>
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
</item 30>

<item 31>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Theirs was another colossal effort, a far better performance than at Everton or Tottenham, but while Eddie Howe had the luxury of one attacking substitute – in
Alexander Isak – three replacements combined for Milan’s decider: first Luka Jovic found Noah Okafor and he picked out Chukwueze, who placed a shot past Martin
Dubravka.

It was a sign of Newcastle’s determination to win, not to settle for the point and the Europa League place, that they were short-staffed at the back because
centre-back Fabian Schar had charged into the Milan box in open play. Likewise, in a frantic finale, they almost conceded a third: with Dubravka out of his
goal, Theo Hernandez almost scored from the halfway line and Fikayo Tomori hit the post.

As they wonder what might have been, they can reflect on the turning point of Pulisic’s strike, around the time Warren Zaire-Emery drew Paris Saint-Germain
level against Borussia Dortmund.
</item 31>

<item 32>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
Almost 15 minutes had passed by the time Fernández had Chelsea’s first effort of the second half. Palmer came closer from a tight angle but, having cleared the
ensuing corner, Blackburn shot themselves in the foot as they tried to play out. Brittain’s pass was intercepted by Palmer and Sterling curled home from the
edge of the area to give Pochettino some welcome breathing space. Jackson should have made it even more comfortable but blazed over from close range before the
post denied the outstanding Palmer a goal with a deflected shot.

Sterling could and probably should have added to his tally after finding space in behind Blackburn’s defence on more than one occasion in the closing stages.
But it was Palmer who was afforded a standing ovation when he was withdrawn at the end as Chelsea’s supporters celebrated only their fourth home win of the
season – three of them in this competition.
</item 32>

<item 33>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Most of the donors contacted by NBC News did not respond to interview requests; two declined.

The Epoch Times is pouring its revenue back into its own organization and others connected to the Falun Gong religious movement.

In the first half of this year, The Epoch Times spent 65% more on ads than in the first six months of 2022, with about half of its budget going to the X
platform, formerly Twitter, according to the market intelligence firm Sensor Tower. Other recent ad buys were made on the right-wing sites Drudge Report,
Breitbart and Rumble.

The Epoch Times paid a company called Data Managing Corporation $2.7 million for advertising services in 2021, according to tax documents. The company’s listed
address is a single-family home in New Jersey owned by a reporter for The Epoch Times, who did not return requests for comment.
</item 33>

<item 34>
Paul Mitchell signed Tottenham and Chelsea superstars, fell out with Daniel Levy and has tailor-made plan for Manchester United (TalkSport,
2023-10-16T21:00:00+00:00)
Almost certain to consult Rangnick before any approach from Ratcliffe, Mitchell may be warned off of a club where long-term thinking hasn’t existed.

But, should Ratcliffe get his man, it could signal exactly the change in fortunes he and every supporter has been hoping for at Manchester United.
</item 34>

<item 35>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Epoch Times representatives also deny an affiliation with Falun Gong, despite the two groups’ clear financial and organizational ties: The Epoch Times board
members and most staff are Falun Gong practitioners. The nonprofits behind The Epoch Times and Friends of Falun Gong, the movement’s advocacy organization,
share executives and provide grants and services to each other, according to tax filings. And the newspaper, along with a digital production company and the
heavily advertised dance troupe Shen Yun, make up a nonprofit network that the leader of the religious movement calls “our media.”

Li Hongzhi during an interview in New York in 1999. Henny Ray Abrams / AFP via Getty Images

In 2009, Li Hongzhi came to speak to his followers, volunteers who worked at The Epoch Times’ offices in Manhattan. Li’s instructions for the group were simple.
They needed to reach people outside of the Falun Gong religious community. And they needed to make money. A lot of it.
</item 35>

<item 36>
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
</item 36>

<item 37>
Tottenham’s Unbeaten Run Ends With 4-1 Home Loss to Chelsea (Sport Grill, 2023-11-06T22:18:35+00:00)
Speaking to BBC post-match, Tottenham manager, Ange Postecoglou said: “There was a fair bit going on, a lot of VAR intervention, a hard game for me to analyse
but I am very proud of the players. Right to the end they were trying to create something for us.

“The players couldn’t give any more than they did, part of this game is will, effort and determination and they showed that.”

Tottenham now sit second in the table, whilst Chelsea’s win lifted them up to tenth on goal difference from fellow London rivals, Crystal Palace.

Embed from Getty Images

Having slipped to second in the table over the weekend, Tottenham started with high energy and fluidity which saw Pape Matar Sarr play Son Heung-min through in
the fifth minute, but the South Korea international saw his shot saved by Robert Sanchez.
</item 37>

<item 38>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
(Unlike most major newspapers, The Epoch Times isn't audited by the two major independent collectors of circulation data.) The nonprofit has amassed a fortune,
growing its revenue by a staggering 685% in two years, to $122 million in 2021, according to the group’s most recent tax records.

Its editorial vision — fueled by a right-wing slant and conspiracy theories — is on display in recent reports on how “Jan. 6 Capitol Hill Security Footage
Challenges Key Narratives” and “Meteorologists, Scientists Explain Why There Is ‘No Climate Emergency.’” Its video series include a documentary-style film
alleging widespread vaccine injury and death and an exposé of an alleged world government agenda to harm farmers, cull the population and force survivors to eat
bugs.

What The Epoch Times lacks in standards, it makes up for in style and form, mirroring the aesthetics of journalism — a feature that’s attracted subscribers and
big-name supporters.

Anti-vaccine activist and presidential candidate Robert F. Kennedy Jr.
</item 38>

<item 39>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
Some ambitious, well-funded AI startups want to target both sides. To that end, they would create two entities each tailored to the Chinese and non-Chinese
markets while raising capital in USD and RMB separately.

Not every startup has the resources to pursue a dual-market strategy, so many “sea turtles” wound up leaving China again. While foreign markets present their
own sets of challenges — competition and skepticism toward outsiders — these entrepreneurs perceive a broader, more predictable opportunity in AI in the West.
This reversal of their trajectory has earned them the moniker, guihai, or those who “return overseas.”

Following the turtles

At home, the Western-educated and -trained Chinese entrepreneurs are darlings of local VCs. In Silicon Valley, they are little known to investors. Occasional
media reports that stress their Chinese background further erode trust in potential investors and customers at a time when concerns about national security
already run high.

Even having the Chinese branches of famed American VCs listed on the cap table might deter U.S.
</item 39>

<item 40>
Tottenham’s Unbeaten Run Ends With 4-1 Home Loss to Chelsea (Sport Grill, 2023-11-06T22:18:35+00:00)
Colwill though found himself hooked off at half-time by Mauricio Pochettino for Marc Cucurella, due to his ill-tempered first-half antics.

Upon the restart, Chelsea quickly made their one-man advantage count but their recurring end product issues reared its head, as Palmer rifled wide in the 47th
minute in a fast start from the Blues.

Sterling then broke forward seven minutes later but his shot was blocked by Vicario, before he seconds later broke forward on a counter-attack, which drew a
foul from Udogie who was consequently dismissed to put Spurs down to nine men with 35 minutes left on the clock.

If Chelsea thought that decision boosted their prospects of a second goal then poor finishing looked to be their Achilles heel, as Jackson flicked over the bar
from James’ cutback pass following a short free-kick.

Jackson continued to push for his third goal of the campaign but his 58th minute shot was punched away by Vicario, when then blocked Palmer’s rebound shot.
</item 40>

<item 41>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Three of the seven teams passed, resulting in one first down, one sack and Hurts’ interception. Of these three teams, only the Eagles lost the game.

3. The 49ers lost Sunday when their rookie kicker missed from 41 yards. Is San Francisco wise trusting a championship roster to a rookie’s foot come playoff
time?

The 49ers raised eyebrows among some when they used their second-highest pick in the 2023 draft — a third-round choice, 99th overall — for a kicker. The
selection of Michigan’s Jake Moody gave the 49ers a cost-effective successor to veteran Robbie Gould. General manager John Lynch called Moody a potentially
“foundational” player whose stock in the draft was so high, other teams were trying to trade ahead of San Francisco for a shot at him.

Who do you want lining up the potential winning kick in a Super Bowl?
</item 41>

<item 42>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Manchester United’s century old stadium needs an upgrade. Photograph: Greig Cowie/Shutterstock

Communications

The Glazers treat a microphone or TV camera as United fans do Liverpool or Manchester City: as a fierce enemy. No family member has given a press conference or
interview during their 18-year tenure.
</item 42>

<item 43>
Pochettino looks past James mistake and stakes future on his ‘Chelsea DNA’ (The Guardian, 2023-10-20T21:30:28+00:00)
Arsenal represent an acid test of the progress and the start of a daunting run in the league; after them, Chelsea face Brentford, Tottenham, Manchester City,
Newcastle, Brighton and Manchester United. Pochettino, though, pushed back against the notion that he was seeking a first statement win at the club, something
to ignite his tenure. All he wants are points to drive his team up from 11th in the table.

Pochettino has appeared mired in a selection crisis since his arrival at Chelsea; James only one element of it and he will be without seven others through
injury against Arsenal.

“The moment we have all the squad at a high level and fit, we can say: ‘OK, we are going to Arsenal, Manchester City and we are going to beat you.’ At the
moment, with the circumstances, I don’t think this game is going to be a statement to say: ‘Be careful, Chelsea is coming,’ or something like this.”
</item 43>

<item 44>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
This was a win that felt a lot tighter than it really was: United inexplicably hanging on at the end despite enjoying 28 shots and an xG tally of 4.07. For long
periods United played some of their most authentically thrilling football of the season, a doctrine of relentless attack that had Diogo Dalot flying forward
from right-back even as the minutes ticked down.

It was also a game that felt more chaotic than it really was. In fact the slippery, slingy nature of the play was largely by design: United hollowing out their
midfield in order to throw bodies forward, Chelsea hollowing out theirs in order to leave men up for the breakaway. It was a game that hung on United’s
determination to keep allowing Chelsea counterattacks, and Chelsea’s determination to keep messing them up. It was a game, above all, that hung on the curious
main character energy of Scott McTominay.
</item 44>

<item 45>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
The youngster then cut the ball back to Harry Maguire whose effort rebounded perfectly into the path of McTominay. The Scotland international took one touch
before blasting past Sanchez.

United led for the majority of the first 45 minutes but failed to build on their lead and were pegged back by the former Manchester City man, Cole Palmer. The
21-year-old, who made the transfer from the Etihad Stadium to Stamford Bridge in August, stroked the ball into the far corner with deadly accuracy. It was his
fifth Premier League goal of the season and his first from open play.

But United continued to put Chelsea under pressure in the second half and after numerous attempts, McTominay headed powerfully past Sanchez. The Scotsman had
seven shots, his most ever in a league game. Despite a flurry of late attacks driven by Reece James, Ten Hag's team stood strong and held on to see out the
victory.
</item 45>

<item 46>
City old boy has final say for Chelsea in eight-goal thriller, supreme Salah leads Liverpool surge (The Roar | Sports Writers Blog, 2023-11-12T20:48:50+00:00)
C̶o̶l̶e̶ Cold Palmer.#OptusSport pic.twitter.com/pfKM5QbLxH — Optus Sport (@OptusSport) November 12, 2023

Chelsea had dented Tottenham’s title ambitions with a wild 4-1 win against Ange Postecoglou’s team on Monday and proved a challenge for City, too, by coming
back from behind three times.

City lead the table on 28 points with Liverpool going into second on 27, above Arsenal on goal difference. Tottenham are fourth on 26 after successive defeats.

Advertisement

Erling Haaland fired City ahead from the penalty spot in the 25th after VAR adjudged Marc Cucurella to have fouled the Norwegian.

Thiago Silva evened the score four minutes later with a header from Conor Gallagher’s corner.
</item 46>

<item 47>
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
</item 47>

<item 48>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
No family member has given a press conference or interview during their 18-year tenure. Ratcliffe has arrived on a ticket of, partly, being the local lad made
good (Failsworth, where he was born, is next to Newton Heath, United’s birthplace) so if he proves as silent as the Americans then this will be: a) poor PR; and
b) just plain poor. Football fans can be classed as the most loyal citizens of any society but even the faith of United enthusiasts has been stretched by the
cold relationship created by the Glazers’ stance regarding communication. A tap-in, then, for Ratcliffe is to remedy this by opening and maintaining a regular
line into supporters.

The Glazer family have little relationship with the Manchester United fans – something Ratcliffe would do well to avoid.
</item 48>

<item 49>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
GO DEEPER USWNT's Emma Hayes hire could create a problem in preparation for the Olympics

What’s next for Chelsea?

Questions surrounding Hayes’ future have cropped up previously in her tenure at Chelsea. She was linked to several jobs in the men’s English Football League in
the past and has always been interested in managing Spain’s national team, although there was never an official conversation with Spain’s federation. So it was
a question of when, not if, Hayes would leave. Still, news of her decision came as a shock to her staff and players.

A few staff members were told on the morning of Nov. 4 before Chelsea’s away game at Aston Villa kicked off at 12.30 p.m. UK time. Most of the other staff
members found out with the players in the post-match meeting minutes before the official club statement, which Hayes had no hand in writing and did not even see
before publication, was released at 3 p.m.
</item 49>

<item 50>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
Uefa’s description of Onana intrigues because it suggests that what Guardiola introduced to the domestic game – a No 1 in Ederson who performs as a de facto
extra defender to maintain fluidity along the backline – has evolved further. The goalkeeper was so advanced as to be a No 6 (rather than, the technical report
posited, a “sweeper-keeper”) who can take up residence in the middle third of his half as his team pushes deep into enemy territory.

Onana did so against City for Internazionale but has this encounter with the champions come too soon for him to function as “the extra man” Ten Hag identifies?
“It also depends on the opposition, how strong is the press, for instance, and how good is the team around him,” the United manager says.

“So if it’s possible – in my philosophy he has to do it every game [but] it is not always possible, so you have to adapt and this what I make clear.
</item 50>

<item 51>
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
</item 51>

<item 52>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
“It’s leaner, obviously,” he said, likening it to how some e-commerce companies might invest in building out their own logistics, and some work with third
parties (Scalable’s banking partners, in lieu of a license, include ING). “Maybe I wouldn’t rule [getting a license] out forever. But right now we’re focusing
on building products and launching new markets and we are faster doing it our way.”

The other big forces that are playing in the market include the looming presence of AI and how it will be used both to manage investing platforms, but also
investments themselves; and the general state of the economy: Generally, markets have been in the doldrums, with inflation, and unfavorable interest rates
bringing a chilling effect to consumers’ inclination to take risks and invest money that could be used more immediately elsewhere.

Scalable’s positioning, as it is with others like it, is that it leaves the door open for smaller and more incremental buy-ins from its customers.
</item 52>

<item 53>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Eagles come to mind after falling 20-14 to the Jets.

Most would agree teams have gotten smarter in their handling of fourth-down situations, going for it when it makes sense, instead of punting almost out of
habit. Making the aggressive play to win can absolutely be the smart play, regardless of results. It’s progress when teams seriously wrestle with these
questions, not just on fourth down, but in all aspects of their strategy.

But when the Eagles tossed a killer interception on third-and-9 from their own 46-yard line while protecting a 14-12 lead against the Jets with two minutes left
in the fourth quarter, a longtime NFL exec reached out with a question: “Have we come too far with coaches wanting to ‘win’ the game instead of sometimes being
more traditional?”

His point: Philadelphia could have run the ball on third-and-9, then punted from around midfield.
</item 53>

<item 54>
Tottenham’s Unbeaten Run Ends With 4-1 Home Loss to Chelsea (Sport Grill, 2023-11-06T22:18:35+00:00)
Sterling meanwhile scored for Chelsea amidst that incident seconds later but his goal was ruled out for handball, after his first shot rebounded off Porro onto
his right arm before he put the ball away beyond Vicario.

Sterling though had found himself the subject of a reckless tackle from Udogie two minutes earlier, with the Italian getting away with a yellow card.

Fernandez and Thiago Silva then saw shots go wide for Chelsea but tensions soon hit boiling point in the 28th minute, as Moises Caicedo had an equalising goal
disallowd due to Jackson interfering with play as the Colombian delivered his shot upon goal.

Romero meanwhile clipped Fernandez inside the box with a high-footed challenge which sent his compatriot to ground, and resulted in a red card for the Spus
defender following a lengthy VAR review and referee – Michael Oliver awarded Chelsea a penalty.
</item 54>

<item 55>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
That raises doubts over the future of current sporting director John Murtough and chief executive Richard Arnold, although manager Erik ten Hag is believed to
be on a solid footing despite United’s poor start to the season.

Expect Sir Dave Brailsford, the mastermind behind Team GB’s cycling success at the London 2012 Olympics and director of sport for Ratcliffe’s company INEOS, to
have a prominent role in any reshuffle.

Ratcliffe also has ambitious plans to upgrade Old Trafford and turn it into a 90,000-seat stadium.

He wants the deal ratified in time for the January transfer window, however due to FFP concerns, there is no guarantees United will be able to spend big.

Despite the fact he turns 71 a day before the board meeting, it appears Ratcliffe’s plans centre around long-term stability and success rather than a short-term
turnaround in United’s fortunes.
</item 55>

<item 56>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Revisiting the NBA caricature back in time, the New York Knicks became the first all-Black team in 1979. But their fans made their disapproval very apparent.
“It wasn’t so much New York attitudes, but fans around the league let you know how they felt about you as an opponent and as a Black man as well,” Knicks star
Earl Monroe told Newsday.

USA Today via Reuters May 15, 2021; San Antonio, Texas, USA; Phoenix Suns forward Torrey Craig (12) and San Antonio Spurs forward Keldon Johnson (3) fight for
loose ball as Suns guards Devin Booker (1) and Chris Paul (3) look on in the third quarterat AT&T Center. Mandatory Credit: Scott Wachter-USA TODAY Sports

We could list out all the scandals, fights, and controversies here, but you get the idea.
</item 56>

<item 57>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Steinhauser said that a series of interviews and introductions with politicians and media figures at that year’s Conservative Political Action Conference
offered access to a wider conservative audience. The Epoch Times was a “supporting sponsor” for this year’s conference.

“They take advantage of every opportunity,” Steinhauser, who is not currently working for The Epoch Times, continued. “They studied digital marketing. They
learned how to work the system. And they did it. They're smarter than people give them credit for, and they’ve got the money to back it up.”

As a nonprofit, The Epoch Times is exempt from most federal taxes. Its mission, according to tax filings, is independent journalism, “outside of political
interests and the pursuit of profit, for the public benefit and to be truly responsible to society.”

Neither the chairman nor the editor-in-chief of The Epoch Times returned multiple requests for comment. Representatives for The Epoch Times have previously
defended it against critical reporting, labeling reports of the paper’s conservative mission, and its penchant for misinformation, “smears.”
</item 57>

<item 58>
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
</item 58>

<item 59>
Tottenham’s Unbeaten Run Ends With 4-1 Home Loss to Chelsea (Sport Grill, 2023-11-06T22:18:35+00:00)
The 22 year-old first turned in Connor Gallagaher’s 94th minute pass followed by a clinical strike from Palmer’s pass in the 97th minute, which secured Jackson
his first Premier League hat-trick of his career.

Postecoglou meanwhile suffered a first home defeat as a manager since he began his 52-match unbeaten home run in November 2020 during his time at Yokohama F.
Marinos, then two-year spell at Celtic plus now Tottenham.

What’s Next?

Tottenham continue their push for the Premier League title with a trip to Wolves on Saturday 11 November, with kick-off at Molineux set for 12:30pm GMT live on
TNT Sport 1 in the UK.

Chelsea host Spurs’ title rivals, Manchester City on Sunday 12 November at 4:30pm at Stamford Bridge, live on Sky Sports in the UK.

Team News

Tottenham: Guglielmo Vicario, Pedro Porro, Cristian Romeero,
</item 59>

<item 60>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
after newsletter promotion

Liverpool manager Jürgen Klopp, pictured during training on Friday, says his side ‘is a very talented group, a creative group … but we have to organise
protection’. Photograph: Andrew Powell/Liverpool FC/Getty Images

“I like to build a team from the defensive side,” he said. “I’m not sure it’s possible again nowadays when you’re in the middle of something. Imagine if we kept
clean sheets but didn’t create. You have time for these things when you are new [to a club], when things are under average before you come in and you are 14th.
Then everyone is happy when you get some results. We are not like that. Our team is not set up like that. We have a really talented group, a creative group in a
football sense, and we have to use that. But we have to organise protection. That goes step by step.

“There are a lot of new things for the boys to consider and that takes time.
</item 60>

<item 61>
City old boy has final say for Chelsea in eight-goal thriller, supreme Salah leads Liverpool surge (The Roar | Sports Writers Blog, 2023-11-12T20:48:50+00:00)
They are so dangerous. Liverpool couldn’t do it. They were much better than Arsenal. It’s Chelsea. They have speed, physicality and a bench. We go into the
international break top of the league and I didn’t expect that after the Arsenal defeat.”

While Tottenham are now fourth, two points adrift, City are just a point clear of second-placed Liverpool, who beat Brentford 3-0 with Mohamed Salah continuing
his remarkable Anfield scoring record with two more goals to bring up his 200th in English football.

???????????????????????????????????? passing football from Liverpool – and Mo Salah finishes it off! ????



The Reds break the deadlock against Brentford after two earlier efforts were disallowed by VAR.



Stream #PLGoalRush LIVE ????
</item 61>

<item 62>
Chelsea and England star Cole Palmer: ‘The most annoying thing about moving down south? The traffic’ (The Independent - Sports, 2023-11-15T22:32:05+00:00)
That is an understatement. And if there seemed a risk involved in swapping the stability of City for the seeming madhouse of Stamford Bridge, there was evidence
of more cool-headed thinking from a 21-year-old. Chelsea have been manic buyers but he said: “I did look at how many players were there but I don’t think people
realise how many players they actually got rid off, as well.”

The departures of, among others, Mason Mount, Kai Havertz, Christian Pulisic and Joao Felix, meant there could be opportunities in the attacking midfield
positions. “I looked at the squad and thought: ‘If I go there and know what I can do then I’ll have the chance of playing’,” he said. “And thankfully it’s
happened.” If there seemed plenty of traffic in the queue for places in Southgate’s attack, Palmer seems to have accelerated past several rivals. Now an England
debut could follow in the next week.
</item 62>

<item 63>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
She will not work with the U.S. in international windows.

“I’m here until the end,” she said in her press conference on Friday. “I haven’t died, I haven’t gone anywhere. I’m here, doing this job. My full focus and
attention is on what I do for Chelsea.”

Advertisement

Hayes could be tied up with Chelsea as late as May 25 if the London club makes the Champions League final; notably, an international window that would
theoretically be Hayes’ first in charge begins just two days later, on May 27.

However, there are ways in which the arrangement will benefit U.S. Soccer. The federation won’t owe any compensation to Chelsea, and Hayes will be fully
committed to the program, with a move to Chicago in the works for next year following the completion of her time in London. Eventually, she’s expected to
relocate to Atlanta thanks to U.S. Soccer’s planned combined headquarters and national training facility in Georgia.
</item 63>

<item 64>
City old boy has final say for Chelsea in eight-goal thriller, supreme Salah leads Liverpool surge (The Roar | Sports Writers Blog, 2023-11-12T20:48:50+00:00)
Manchester City won't care. Limbs in the away end at Stamford Bridge.



WATCH | https://t.co/HPhtrVhoVE#OptusSport pic.twitter.com/DWcenGZudc — Optus Sport (@OptusSport) November 12, 2023

Chelsea boss Mauricio Pochettino said: “That is why we always say the Premier League is the best in the world. We want to do something special here and this is
how we need to play. We scored four goals against the best team in the world. It’s good to go into the international break like this.

“The approach of the game was good. We were brave. That is the idea of football. I am so proud and happy. The players never gave up. The reaction of the players
was amazing.”

Pochettino struggled to stay composed during the game and apologised for his behaviour.
</item 64>

<item 65>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
Also, given he is currently in arbitration with the Yankees, it adds to his trade chances. The reason is that the team won’t want to lose the opportunity to
cash in some money from his trade. The decision appears promising as the team seeks a shift, but the data tells a different story. Gleyber Torres’s Exit Becomes
the Talk of the Town as the Yankees Look for a Rebuild The New York Yankees have been in the news since the league stage ended. First, because of the
possibility of a third-party audit, which was later shunted out. Later, the comments from Aaron Judge brought a lot of attention to the workings of the team,
conflicts, and divisions between the core four. Now it’s the assumptions of changes with the idea of cutting down the $300 million budget for the next season.
One name that is making the rounds for an exit is Gleyber Torres.
</item 65>

<item 66>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
Crazy. We had to learn to control the game. It is all the things that happen with time – there is no shortcut to that. With the signs we showed so far I am
absolutely fine but I don’t know the final destination, I can’t even see that yet, but it is not a problem because other teams have similar problems. It is
about how quick we can make the steps and that is what we are working on every day but the problem now is how could we work since Brighton [where Liverpool drew
2-2]? We had three, with a goalie, first-team players in training until Wednesday. Tomorrow we have to play with what we did so far but in general you have to
gain stability bit by bit.”

It has arrived in attack, where Darwin Núñez’s influence has improved considerably since his match-winning cameo for the 10 men of Liverpool at Newcastle.
</item 66>

<item 67>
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
</item 67>

<item 68>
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
</item 68>

<item 69>
Chelsea and England star Cole Palmer: ‘The most annoying thing about moving down south? The traffic’ (The Independent - Sports, 2023-11-15T22:32:05+00:00)
“I was always breaking her pipes,” he recalled. He has come a long way since then; particularly in 2023. “Yeah, it’s been crazy,” he said. “The changes have
happened so fast. From winning the Euros to signing for Chelsea then getting signed up here.”

Palmer chats with Arsenal winger Bukayo Saka (The FA/Getty)

His part in England Under-21s’ European Championship win may have caught Gareth Southgate’s eye. His immediate decision was whether he had done enough to
impress Pep Guardiola. There had been interest in taking him on loan, from Brighton and Burnley and RB Leipzig. City decided that he could only leave on a
permanent deal and Chelsea forked out £42.5m. “Who knows what would have happened if I had stayed?” Palmer mused. “Maybe I would have played more, maybe not.
But I think the decision to go to Chelsea so far is paying off.”

That is an understatement.
</item 69>

<item 70>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
Imagine what Manchester United could do if Erik ten Hag hadn’t already lost the dressing room. Yes, it’s been another of those weeks at Old Trafford: rancour,
rumour and recrimination, barbs in the press and barbs at the press, defeat at Newcastle followed by this stirring recovery against Chelsea, and the startling
realisation that United are now three points behind Manchester City. It’s still only Thursday, by the way.

Perhaps ultimately this win only buys Ten Hag a few days’ grace, a warm flume of goodwill that lasts only as long as it takes for Dominic Solanke to run through
on goal for Bournemouth on Saturday afternoon. Back in the grip of crisis, back in the now-familiar lexicon of surly unsourced stories about dressing room
discontent. Such is the way of things at football’s most reliable content provider. This beast must always eat.

But block out the noise for just a moment, as of course United cannot, and something interesting is happening here.
</item 70>

<item 71>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
17, 2020 Stamford Bridge Chelsea 0-2 Man United League Cup Oct. 30, 2019 Stamford Bridge Chelsea 1-2 Man United Premier League Aug. 11, 2019 Old Trafford Man
United 4-0 Chelsea

Do Man United vs Chelsea have a rivalry?

Although the matches between United and Chelsea have tended to be closely contested, they do not have as fierce a rivalry as the Red Devils do with the likes of
Manchester City and Liverpool, or the west London club holds with neighbours such as Tottenham and Arsenal.

Abramovich's takeover gave Chelsea a new level of wealth that temporarily turned them into the dominant force in the English game, briefly supplanting United,
who had won the title in eight of the previous 12 Premier League seasons.
</item 71>

<item 72>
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
</item 72>

<item 73>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
What do the Giants’ and Vikings’ ownerships think?

“The best first year can be that 7-10 season where you show some promise,” a veteran coach with experience on a half-dozen teams said. “The Giants won a bunch
of games early, people were heaping praise on the head coach, people get the expectation of what the quarterback can be. But oftentimes, you know different
internally because you know the house you are living in. You are inside the walls every single day and you know where the roof leaks, where the foundation is
cracked.”

Buffalo managed such a situation well. The Bills surprisingly reached the playoffs in their first season under Sean McDermott, a euphoric moment after a 17-year
playoff drought. They went 6-10 the next year, then began a steady rise behind Josh Allen and a top defense. There isn’t a Josh Allen on the Giants or Vikings.
</item 73>

<item 74>
Craft beer and cheese boxes: Swans tap into something ‘uniquely Sydney’ to draw AFLW crowds | Jack Snape (The Guardian, 2023-10-26T23:42:29+00:00)
But more modest attendances in subsequent games, including two sub-2,000 crowds in Perth, suggest the popularity of the Matildas’ run to the semi-finals has
only had a limited impact on support for domestic women’s sport.

skip past newsletter promotion Sign up to Australia Sport Free newsletter Get a daily roundup of the latest sports news, features and comment from our
Australian sports desk Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see
our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google
reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

Livingstone said the “green and gold fever” associated with the Women’s World Cup was a one-off and the AFL has plans in place for long-term growth.
</item 74>

<item 75>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
And critically, Microsoft has a habit of making its big blockbuster games available to play on Game Pass, for a monthly fee, on the first day they release.

Image source, EPA-EFE Image caption, Bethesda, which is owned by Microsoft, launched its new game Starfield in 2023 - but only on Xbox and PC

It's up to gamers to decide for themselves whether it's a better deal to buy the game or pay to access it.

But it is worth noting this concerned the UK regulator so much it made sure Activision Blizzard games couldn't be streamed exclusively on Xbox for 15 years.

That might be because Microsoft has form here - when the hotly anticipated Starfield came out in September 2023 to critical acclaim, it was available
exclusively on PC and Xbox, and playable on Game Pass from day one.

If games are still on PlayStation, what's in it for Microsoft?

Even with games still able to appear on PlayStation, it's Microsoft who will be winning out.
</item 75>

<item 76>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Old Trafford (and the training ground)

To find an apt shorthand for the lurching ship that is United, end the search at the roof of their stadium where on Manchester’s (many) wet days rain leaks
through. Old Trafford remains a storied venue but as it continues to crumble the tale of disrepair has become a central narrative in its recent history. As
Premier League titles have become scarce (zero in a decade) the tale of neglect of a ground that dates to 1910 is emblematic of the Glazers’ quasi‑absentee
proprietorship. Ratcliffe will invest $300m (£237m) into infrastructure but this is small beer when considering the multibillion-pound facelift or new venue
required. There is also the cramped Carrington base: as on Sir Matt Busby Way, the footprint is large at the training ground but the configuration and
facilities are ageing – badly.
</item 76>

<item 77>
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
</item 77>

<item 78>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Advertisement

The hiring process included multiple rounds of evaluation, with the list of candidates becoming smaller each time. The first pass was driven purely by data,
which was then whittled down to a double-digit list Crocker was considering as of September, and then a final shortlist, which also included Tony Gustavsson,
head coach of Australia. Multiple sources confirmed both Hayes and Gustavsson flew to the U.S. for interviews.

One source who was briefed on the situation said the federation had also checked in on the availability of Sarina Wiegman, despite clear messaging from both the
English FA and Wiegman herself in August. “I’m staying out of it. I’ve heard it (from the press officer) but no, I’m with England and I’m really happy with
England, and I have a contract until 2025,” Wiegman said. A representative from her camp declined to comment for this story.
</item 78>

<item 79>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
At the same time, domestic RMB funds play an increasing role in funding critical tech sectors. Zhipu AI, one of China’s most ambitious challengers to OpenAI,
for instance, raised financing in RMB instead of USD.

Even having the Chinese branches of famed American VCs listed on the cap table might deter U.S. investors from funding Chinese founders in their backyard. Local
investors are now shunning Chinese “links”, of which definition is ever evolving and broadening, at all costs.

The country’s USD investors continue to deploy capital in industries that aren’t in the crosshairs of U.S.-China competition, but overall, their activity has
dwindled significantly due to the changing regulatory and geopolitical currents, coupled with a slowing economy. The year 2022 saw just $14.5 billion invested
in Chinese companies by U.S.-headquartered VCs, compared to $45.4 billion the year before, according to a report from research firm PitchBook.
</item 79>

<item 80>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
“If before the game someone offered Philly to put its defense against Zach Wilson on a need-field-goal drive starting inside his own 15 with no timeouts and a
minute left, you think they would have taken it?”

In the situation Sunday, the Jets’ offense had netted 19 yards on its previous three possessions, producing one field goal on a drive that gained 16 of those
yards. The Eagles had already suffered three turnovers. They knew Wilson would be taking over deep in his territory with very little time remaining.

Advertisement

“To me, these are exactly the type of factors that a coach needs to consider when deciding,” the exec said. “I think they were ignored here.”

The situation Philly faced against the Jets was the seventh time since 2000 that a team leading by 1-2 points in the final two minutes faced third down with
7-10 yards to go from the minus-40 yard line to midfield, with the opponent holding no timeouts.
</item 80>

<item 81>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Sign up to Miguel Delaney’s Reading the Game newsletter sent straight to your inbox for free Sign up to Miguel’s Delaney’s free weekly newsletter Please enter a
valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our
privacy notice Thanks for signing up to the

Football email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

It was the sequel Newcastle United did not want, the second cruel comeback in as many Champions League games. For some 45 minutes, including half-time, they
could savour the sight of a table that showed them in second, permitting them to imagine a date with Real Madrid or Bayern Munich in the knockout stages. And
then, little more than half an hour, they were ejected from Europe altogether.

Christian Pulisic’s equaliser threatened to condemn them to the Europa League.
</item 81>

<item 82>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
There is the possibility of Hayes retaining a connection to the club via some sort of ambassadorial role, but it’s likely contingent upon a lack of conflict
with the USWNT role and responsibilities. Under American Todd Boehly’s co-ownership, expanding Chelsea’s profile and reach in the U.S. would make sense,
especially with USWNT internationals Catarina Macario and Mia Fishel playing their club football there — and CBS Sports holding WSL rights.

There is, for now, an immediate task for Hayes to focus on. Chelsea faces off against Real Madrid on Wednesday for their first match of the UWCL Champions
League group stage. Her full American arrival will not come for another half a year after that.

(Top photo: Julian Finney/Getty Images)
</item 82>

<item 83>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
Billionaire entrepreneur Mark Cuban, who paid $1.8 million (approx.) in penalties on behalf of his team, the Dallas Mavericks, fondly remembered the former NBA
commissioner David Stern, on his death in January 2020. Stern came and instituted an anti-drug agreement and even banned All-Star player Michal Richardson for
life for drug abuse. The revitalized image of the NBA helped rake in the moolah from sponsors and made it more appealing to fans. He even went against the tide
to open up the Olympic basketball competition to NBA players resulting in the famous “Dream Team” of 1992. America has never failed to win a medal in the 19
Olympic basketball games that it has played since then.

ADVERTISEMENT Article continues below this ad

The NFL has had its fair share of, um, let’s say, “bumps” down the road as well.
</item 83>

<item 84>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
2023 has been a topsy-turvy year for many teams. While some have outshone others, these 5 teams are at a crossroads, with a common stifling problem. Amid the
heavy restructuring that many of the MLB teams have seen of late, there are pentagonal vacancies for managers. The New York Mets, the Los Angeles Angels, the
Houston Astros, the Cleveland Guardians, and the San Diego Padres are in dire need of filling up the managerial position as the year ends.

America’s Favorite Video Today

While some team representatives skim through names within the MLB world, some hope to look for an outside hire. It could be a risky state for all of them.
Nevertheless, there are many possibilities and roadblocks one might encounter. Be it budgetary issues, past performance, or availability of candidates, these
teams have not had success in putting a pin on one candidate. That said, the skipper market is abuzz!
</item 84>

<item 85>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
Manchester United would love a repeat of last season's 4-1 home win over Chelsea when the Blues visit Old Trafford this Wednesday.

The pressure on United has grown again following their lacklustre 1-0 defeat at Newcastle on Saturday and another setback against a Chelsea side – who beat
Brighton & Hove Albion 3-2 the following day – would worsen the misery around Old Trafford.

Two heavyweights of world football, United and Chelsea are two of only seven teams to have won the modern Premier League and are only behind Liverpool when it
comes to English success with European trophies.

Chelsea's recent record against United is poor, but they have won the Premier League twice since United last did so in the 2012/13 season and could exploit the
poor form of Ten Hag's side here.

The Sporting News looks at a rivalry that stretches back decades and has been sharply in focus over recent years.
</item 85>

<item 86>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
’s most extreme right-wing stories.

There was plenty to write about: An election marred by disinformation, the bubbling culture wars and, most helpful for a media company missioned with ending the
Chinese Communist Party, a pandemic originating from China provided endless opportunities for takes that aligned with hawkish conservatives and conspiracy
theorists.

The Epoch Times was early to lay blame on China for Covid — labeling it the “CCP Virus” in its coverage. (The origin of the outbreak is unknown; the best
evidence still points to natural transmission from an animal market.) China’s documented handling of the virus, including withholding information from
researchers, a crackdown on whistleblowers and an authoritarian public health response, added credibility to The Epoch Times’ unproven claims.

“The dynamic for The Epoch Times changed in 2020, partly because of their criticism of China around Covid,” said A.J. Bauer, an assistant journalism professor
at the University of Alabama who studies conservative media.
</item 86>

<item 87>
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
</item 87>

<item 88>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
“Certain things [here] are different,” shrugs Ten Hag when asked why the No 1 is taking time to settle in England. “OK it is 11-v-11, and it is about attacking,
defending, transition. But there is more: the approach to the game, the speed of the game, the intensity. The varieties in styles. So there is absolutely a
difference and players need to adjust, need time to do so.”

Last season’s derby at Old Trafford ended in a 2-1 win for United. Bruno Fernandes’s equaliser was controversial with Marcus Rashford offside but not so the
goal was chalked off as he had not touched the ball. So far this term the captain has scored two goals in 12 United appearances and Ten Hag has no doubt he can
be a major factor in Sunday’s showdown.

“If he does [score] again, I’ll be happy,” the manager says. “Bruno is an [effective] player when we have a lot of the ball.
</item 88>

<item 89>
City old boy has final say for Chelsea in eight-goal thriller, supreme Salah leads Liverpool surge (The Roar | Sports Writers Blog, 2023-11-12T20:48:50+00:00)
Sheffield United clawed their way off the bottom of the table with their 1-1 draw at Brighton, while Tomas Soucek grabbed a late winner as West Ham came from
behind at the London Stadium to beat Nottingham Forest 3-2.
</item 89>

<item 90>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
It will be interesting to see how the most successful team approaches this. Will they be able to find genuine replacements on the market? Only time will tell.
His trading is not worth it for the Yankees, which will further reduce the options in the outfield. With rookies and the farm not compensating for the demand,
it would be a big ask for them to fulfill. With Jasson Dominguez Anthony Rizzo , and DJ LeMahieu

Watch the Story: Ranking the New York Yankees Biggest World Series Failures
</item 90>

<item 91>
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
</item 91>

<item 92>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
As and when it does get as far as a vote, Ratcliffe can be confident it will be ratified seeing as half of the 12-strong board are members of the Glazer family
and in the event of a split vote, Joel and Avram as co-chairmen will have the deciding say.

Even once the final deal is agreed, it is likely to take at least a couple of months for Ratcliffe to pass the Premier League’s owners and directors test, which
has been made more stringent since Portsmouth became the first top-flight side to go into administration in 2010.

5 Ratcliffe, one of Britain's wealthiest men, previously tried to buy Chelsea

WHAT DOES THE FUTURE LOOK LIKE UNDER RATCLIFFE’S INEOS GROUP?

Ratcliffe is demanding an executive role and overall control of day-to-day football matters and plans to appoint his own sporting director, with former
Tottenham and Southampton transfer guru Paul Mitchell one of the main names in the frame.
</item 92>

<item 93>
Billie Jean King sees progress in her crusade for more investment women’s sports: 'We’re kind of at a tipping point' (Fortune, 2023-10-13T22:26:03+00:00)
How the heck did we do that?

You’ve said the King-Riggs match was about social change, women standing up for themselves in all areas.

It was really about men, too. Because men started to shift a little. Obama was 12 years old when he saw the King-Riggs match. He said it affected him a lot.
Guys are much better thinking about their daughters than they used to be. All these things add up.

You’re part of ownership groups for pro sports. How did you get involved in women’s pro hockey, which will have teams in Boston, New York, Minnesota, Toronto,
Ottawa and Montreal?

The PWHL, it’s really exciting. It took five years. Plus, it took all those years of the other leagues, everyone trying. (U.S. Olympic gold medalist) Kendall
Coyne said, ‘can you help us?’ We need to have a league where the very best players will play.
</item 93>

<item 94>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
That he can shout down the noise in the short term while building something in the long term. Right now, in the raptured afterglow of a big win, it feels like a
gamble being won. But best to come back and check in a few days, just to make sure.
</item 94>

<item 95>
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
</item 95>

<item 96>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
A representative from her camp declined to comment for this story.

Crocker said in September that the final interviews would include lengthy technical and tactical assessments, as well as questions to determine the candidates’
cultural fit. He and the federation stayed fairly consistent on their desired start date since the head coach role opened in August, but that became one of the
major concessions made by U.S. Soccer in selecting Hayes.

She’s headed Stateside 🇺🇸 U.S. Soccer has appointed Emma Hayes as the 10th full-time head coach in #USWNT history » https://t.co/sR7qfSnWVx Welcome, Emma!
pic.twitter.com/WYn6Sg9RmX — U.S. Women's National Soccer Team (@USWNT) November 14, 2023

Hayes will remain exclusively with Chelsea through the end of their WSL campaign and the Champions League season. She will not work with the U.S. in
international windows.
</item 96>

<item 97>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
The Jets would have taken possession with barely more than a minute remaining, no timeouts and Zach Wilson behind center facing a ferocious Eagles pass rush.
Was having Hurts pass in a situation when gaining a first down is unlikely the smart play under the circumstances?

“Are coaches not willing to go against the slight statistical benefit that WPA (win probability added) provides?” the exec asked. “Is it no longer OK to let
your defense win the game when it clearly has a huge talent/performance advantage? This Eagles game was 14-12, not 37-35.”

Critics attuned to the trend toward aggressiveness pounce when teams pass up chances to go for the kill. Coaches know team owners tend to be fans, not football
strategists. They know owners listen to these criticisms. That can provide an incentive to make the aggressive play, to go down swinging.

“Everybody thinks they are playing Brady, Manning or Rodgers in two-minute,” a veteran coach said.
</item 97>

<item 98>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
TIMELINE OF THE TAKEOVER SAGA

It was in November 2022 as Qatar became the centre of the football universe during the controversial 2022 World Cup that the Glazers revealed they were looking
to cash in all or at least some of their shares.

The bombshell announcement was seen by the majority of Manchester United fans as the beginning of the end of the divisive and destructive regime that began with
a now-outlawed leveraged buyout in 2005 and saddled the club with debts that at one stage soared to as high as £1bn.

Brothers Joel and Avram, the two most hands-on of the six Glazer siblings who have overall control of United, had instructed the New York-based Raine banking
group to handle the bidding process.
</item 98>

<item 99>
Ten Hag demands both positivity and pragmatism from erratic Onana (The Guardian, 2023-10-28T21:30:25+00:00)
“Bruno is an [effective] player when we have a lot of the ball. Then he is at his best. And there are games against top teams when you have less of the ball. So
then it is about taking benefit from [any attacking] moments and for the rest you have to work hard for the team. And to get a result because that is the most
important, that the team is winning.”

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply.
</item 99>

<item 100>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
The 1990s were a hell of a decade. They still are around here.

'We've lost decisive players': Ten Hag says injuries were key to Champions League exit – video

So much for the good news then. The bad news is that Ten Hag’s United have now compiled arguably the worst performance by any English team in a Champions League
group stage. OK, it’s no Blackburn Rovers. But there are extra marks here for United’s pedigree, for the fact the group really wasn’t much of a group, and for
United managing to finish bottom, shipping 15 goals in the process, more than any other English team ever.

Plus of course there were just so many moments of farce along the way, a six-part saga of chaos, collapse and laughter in the dark. We remember Onana diving out
of the way of the ball in Munich. We remember Onana also diving out of the way of the ball in Istanbul.
</item 100>

<item 101>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
Ten Hag has just told MUTV that Chelsea do not "like to defend" and that United must take advantage of that this evening.

45 mins until kickoff: Raheem Sterling has failed to score in any of his 24 matches against Man United. Could tonight be the ex-Liverpool and Man City player's
night?

1 hour until kickoff: Team news is in! The eyebrow-raising decision from Erik ten Hag is that Marcus Rashford starts from the bench. Mauricio Pochettino starts
the former Man City man, Cole Palmer.

1 hour 30 mins until kickoff: Chelsea have won three of their last four Premier League away games but are without a league win at Old Trafford since 2013...

2 hours until kickoff: It's been a relatively busy start to the week off the pitch for Erik ten Hag, it's time to see what happens on it.

"I had to set some standards"
</item 101>

<item 102>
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
</item 102>

<item 103>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
From Colin Kaepernick taking a knee during the national anthem to protest against racism, to domestic violence by players, to the Deflategate and Bountygate
scandals. But there have been bigger crises as well. The Union of Concerned Scientists accused the NFL of trying to intimidate scientists studying the link
between CTE and pro football. The NFL is already way past other leagues in terms of revenue, and now with the pivotal shift in its strategy, “America’s favorite
pastime” is on its way to world domination.

ADVERTISEMENT Article continues below this ad

Editorial Disclaimer: The views expressed are those of the author and do not necessarily reflect the views of EssentiallySports.

Watch This Story: Will Patrick Mahomes Eclipse Tom Brady as the NFL Goat? Travis Kelce Responds
</item 103>

<item 104>
Ten Hag’s Manchester United stand up and die at club stuck in the past tense | Barney Ronay (The Guardian, 2023-12-12T23:53:03+00:00)
After all that pressure, all that tender hope, it looked a bit like a training goal.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

And that was pretty much that. From here United’s season continues to narrow. They can’t win the league now, can’t win the Champions League, can’t win the
Carabao Cup.
</item 104>

<item 105>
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
</item 105>

<item 106>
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
</item 106>

<item 107>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Anti-vaccine activist and presidential candidate Robert F. Kennedy Jr. calls The Epoch Times a daily read, among his most trusted news sources. “They have a
real bias against China, but on other reporting, they’re very courageous and it’s real journalism,” Kennedy said in an interview with NBC News this summer.

In July, Rep. Ralph Norman, R-S.C., recited the history of The Epoch Times into the congressional record. “This is all about one word: freedom,” Norman said.

The Epoch Times has yet to throw its weight behind a candidate for 2024, but heading into the election cycle, it is moving into new and bigger office spaces and
production studios in California, hiring mainstream news veterans who are not affiliated with Falun Gong, and revving up an ad-buying blitz.

“They achieved the goal,” said Brendan Steinhauser, a Texas-based Republican strategist hired by The Epoch Times in 2018 to open doors to conservative
politicians and players.
</item 107>

<item 108>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Through the early aughts, The Epoch Times grew from an online effort to a weekly physical newspaper, with a home base in New York and a TV production company,
New Tang Dynasty Television. It raised money from followers and was staffed by unpaid volunteers. It ran aggregated articles on international issues from Voice
of America next to Thanksgiving Day explainers, dispatches from Falun Gong parades, and exposés on atrocities alleged to have been committed by the Chinese
Communist Party.

By 2019, it had gone mostly digital and was spending millions of dollars on creating a network of Facebook pages and groups and running aggressive pro-Trump ad
campaigns. The move toward explicit support of Republicans, despite Li’s teachings to stay away from U.S. politics, was foreshadowed by Li’s comments at a Falun
Gong conference a year before.

Li said that Falun Gong’s media ought to put a “constructive” spin on the news, to advance the group’s aims.
</item 108>

<item 109>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
Driven by a confluence of factors, from China’s crackdown on the tech industry to escalating U.S.-China tensions, some of these investors are now turning their
gaze to opportunities abroad, tracing the footsteps of a new generation of Chinese-founded startups that are expanding overseas.

Between a rock and a hard place

Since their entry into China in the late 1990s, American venture capital firms, led by powerhouses like Sequoia Capital, IDG Capital and GGV, have played a
major role in funding high-risk, high-reward startups in the country’s consumer internet sector. This two-decade-long mutually beneficial relationship, however,
now hangs in the balance as changes at home and abroad diminish the pool of investment opportunities for outside financiers.

In recent years, Beijing’s sweeping tech crackdowns have introduced a new sense of uncertainty to investors.
</item 109>

<item 110>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
By rule, any contact by the ball with the arm or hand of an attacking player is an automatic foul, regardless of arm position, intent, or any other factor.
Thus, the goal was disallowed.

Correct decision to rule out Sterling's goal? pic.twitter.com/VKnrNC0Y0K — Football Tweet ⚽ (@Football__Tweet) November 6, 2023

Cristian Romero sent off on VAR review, Chelsea awarded penalty

In what was easily the defining moment of the match, Chelsea were ultimately awarded a penalty after a wild passage of play in the 31st minute where they
initially put the ball in the back of the net. The goal was ruled out, but a penalty was eventually given along with the first red card.

The ball pinged around the Tottenham penalty area wildly with Spurs unable to clear after blocking multiple efforts, until Moises Caicedo finally buried a
long-distance effort with a low finish inside the left post.
</item 110>

<item 111>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
Some 19 of those draws have featured goals for both teams. A 1-1 draw in the fixture is the most common exact scoreline in Premier League history, occurring 14
times.

MORE: Is Raphael Varane leaving Man United?

Last 10 matches between Chelsea and Man City

Competition Date Location Result Premier League May. 25, 2023 Old Trafford Man United 4-1 Chelsea Premier League Oct. 22, 2022 Stamford Bridge Chelsea 1-1 Man
United Premier League Apr. 28, 2022 Old Trafford Man United 1-1 Chelsea Premier League Nov. 28, 2021 Stamford Bridge Chelsea 1-1 Man United Premier League Feb.
28, 2021 Stamford Bridge Chelsea 0-0 Man United Premier League Oct. 24, 2020 Old Trafford Man United 0-0 Chelsea FA Cup Jul. 19, 2020 Wembley Stadium Man United
1-3 Chelsea Premier League Feb.
</item 111>

<item 112>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
70th minute: GOAL! 2-1 United! And it's McTominay who has a brace! It's a great ball to the back post by Garnacho and McTominay meets the header from inside the
six-yard box. He's in terrific goalscoring form and becomes United's top scorer this season.

69th minute: Antony tries one of his trademark curling efforts from the right after cutting in on his left but it's wide of the goal.

62nd minute: Penalty appeal for United! Shaw rockets an attempt goalwards and it looked as though Colwill may have blocked it with his hand. VAR took a quick
look and play continues.

61st minute: Antony's trivela is deflected for a corner, it may have been going wide.

54th minute: Unfortunately for Garnacho, lightning doesn't strike twice. His latest acrobatic effort is well wide of the goal.
</item 112>

<item 113>
Ten Hag responds to Carra: Man Utd have actually improved (Sky Sports, 2023-10-28T21:30:00+00:00)
"In high ball regains, we are a top of the Premier League. In the middle [of the pitch] ball regains, we are top. The pressing is very good. So that's not the
truth, what he [Carragher] is telling."

Please use Chrome browser for a more accessible video player FREE TO WATCH: Highlights from Sheffield United’s Premier League clash with Manchester United

In a fortnight where United have picked up three straight wins against Brentford, Sheffield United and FC Copenhagen, albeit via far from convincing
performances, Christian Eriksen said United still need to find their "balance and routines" this season.

Asked about those comments, Ten Hag said: "We are in the right direction. We have a way to go. I see positives but I see negatives.

"What Christian is referring to is we are not consistently in possession on the level where we can be. Like Arsenal away, the first 30 minutes in Bayern Munich
away. We should do this on a consistent basis.
</item 113>

<item 114>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The performance from Gleyber has been crucial in a season filled with injuries on both fronts. But the Yankees are not favoring his services for the upcoming
season. There are two reasons behind the interest of the Miami Marlins and the push for lower spending. As mlbtraderumors.com suggests, Torres is expected to
earn $15.3 million next year; his trade could save the Yankees some money. The Marlins have been interested in him for a long time, and the Pinstripes can have
a good deal for the outfielder. Considering the advantages, this appears promising. However, is it a worthwhile endeavor? Should the New York Yankees Trade
Gleyber Torres Ahead of the New Season? Nothing has worked well for the New York Yankees this season. They had their worst finish in seven years, even after
having all the resources. The Yankees are seeking a shift in their strategy, which has exceeded their initial expectations.
</item 114>

<item 115>
Chelsea and England star Cole Palmer: ‘The most annoying thing about moving down south? The traffic’ (The Independent - Sports, 2023-11-15T22:32:05+00:00)
The traffic, that’s the biggest thing for me. Everything else I am enjoying. It is hotter than Manchester as well,” he said. Certainly Palmer feels hot property
right now, albeit while exhibiting a certain coolness. He was calm enough to score an injury-time penalty for his new club against his old on Sunday, completing
a 4-4 draw, and cheeky enough to poke his head into a City huddle when they were lining up a free-kick, to the amusement of Erling Haaland.

Perhaps it summed up Palmer’s inability to feel intimidated by anything that he marked his goal against City with a shrug. There was no getting carried away. “I
spent 15 years at the club,” he noted. “I can’t really go and celebrate how I would celebrate if I have scored a 95th-minute equaliser because it would have
been disrespectful.”

The alternative explanation is that Palmer has scored so many major goals in the last few months that this was merely another.
</item 115>

<item 116>
Everton players and fans will be fired up by points penalty, asserts Sean Dyche (The Guardian, 2023-11-24T22:30:32+00:00)
I think they can sense it again. That’s what I think. I think they sense we are getting back to an earthiness, a determined Everton group of players who will
really have a go.”

Dyche declined to comment on the implications of Everton’s punishment for Manchester City, who have been charged with 115 financial breaches by the Premier
League, and deny any wrongdoing, and Chelsea, who are also under investigation by the football authorities.
</item 116>

<item 117>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
“Of course, I’m disappointed to hear things being said in the press. I want to make sure I maintain my own professionalism in everything I do.”

Advertisement

U.S Soccer’s annual financial reports reveal the salaries of their head coaches and other executives. While Berhalter received a new contract this year, his
previous deal that ran from April 2021 to March 2022, earned him $1.6 million, including $300,000 in bonuses. During that same time, Andonovski earned $446,495,
of which only $50,000 was bonus money. With Hayes expected to earn close to $2 million per year in her deal, this will likely create a knock-on effect for other
international women’s coaches negotiating their next contracts.

U.S. Soccer’s rollout of their new head coach has not been an easy one for the federation’s communications staff, considering that Hayes is essentially
unavailable for any formal ceremonies or media appearances until her time with Chelsea is complete.
</item 117>

<item 118>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• Detroit Lions: Have they fixed their defense?

What I think: The Lions are 11.3 EPA per game better on defense from last season to this season, the second-largest gain for any team since last season. The
schedule has something to do with that, but the 2022 defense was so bad, it couldn’t stop Carolina. Detroit will win the NFC North and return to the playoffs,
which will make this season successful no matter what happens from there. But we won’t find out until the postseason just how much better the defense might be,
because the remaining schedule features so many weak offenses. That includes Chicago twice, Green Bay, Denver and Las Vegas.

Exec comment: “Yes, I do buy them. This is a league full of teams who do not really know who they are week to week. Detroit knows who they are, and they play to
their identity. Anytime you know who you are and play to that style, you have a chance to be dangerous.”
</item 118>

<item 119>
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
</item 119>

<item 120>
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
</item 120>

<item 121>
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
</item 121>

<item 122>
Ange aghast as Spurs suffer ‘unbelievable’ West Ham turnaround – with two of the worst goals you’ll see (The Roar | Sports Writers Blog,
2023-12-07T22:28:31+00:00)
“We’ll see what the appeal brings. The mentality is key for me, we took a knock but there have been a lot of knocks here over the last couple of years.

Advertisement

“But the team mentality is growing. I can’t emphasise it enough, the commitment to each other and the connection is a powerful thing because I know we’ve got
quality.”

Eddie Howe’s side are proving one of the most inconsistent in the league, albeit with a lengthy injury list.

In the last month, they have defeated Manchester United, Arsenal and Chelsea – as well as drawing at French heavyweights PSG in the Champions League – but have
now lost comfortably to two cellar dwellers in Everton and Bournemouth.

“We have to do better,” said Howe.

“There are reasons behind every performance and we have struggled to change players. That is a big miss with the quality of players out. The longer you do it,
the harder it gets.
</item 122>

<item 123>
USA vs Germany player ratings: USMNT defensive errors blight positive performance by Pulisic, Weah (Sporting News, 2023-10-14T22:46:31+00:00)
player is, as Christian Pulisic once again backed up his nickname of 'Captain America'. The first half stunner was emblematic of his performance, but beyond
that he constantly proved a threat to German's out-of-position right-back Jonathan Tah.

Pulisic completed 27 of 29 passes, a tidy haul for a player of his attacking intent, and created two chances in addition to getting the goal. His corners remain
awful, and it's a wonder why he is still on duty for that role, but otherwise Pulisic was a menace.

Christian Pulisic with an absolute banger 🚀



Watch USA vs.
</item 123>

<item 124>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our
Privacy Policy . We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

On another night, perhaps Chelsea score from one of these counterattacks. Perhaps in another game United come up against a better finisher than Nicolas Jackson,
who for all his talent looks like a man playing football in a hall of mirrors. This is the high-wire act that Ten Hag is enacting: a daring gamble that United
will gain more going forward than they lose going back.

That once Lisandro Martínez and Raphaël Varane come back, once he brings the defensive line up 10 yards, once Rasmus Højlund hits some form, once Mason Mount
gets up to speed, lawless abandon will begin to resemble a sustainable attacking blueprint.
</item 124>

<item 125>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
However, the NFL does not just want to stop at $18 billion. It wants to become a $27 billion league in 4 years. But it must address a few skeletons in its
closet before reaching that goal.

If you were around in the 1970s (that would make you at least 50 years old today), you would know that the NBA did not have the mass appeal that it enjoys now.
With average game attendance hovering around 8,000 a game, it was one of the darkest periods of the basketball league. Drug abuse, brawls on the hardwood court
that sometimes spilled over onto coaches and players – it wasn’t a pretty sight. As reported in the Washington Post, even though there are no reliable figures
on cocaine use by players, “estimates by people in the game range from 40 percent to 75 percent.”
</item 125>

<item 126>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
It is no wonder Mauricio Pochettino spends most of his time watching Chelsea on the edge of the touchline with his hands clasped tightly in his pockets and a
tense expression on his face.

Even with his side 2-0 up and cruising against Blackburn thanks to goals from Benoît Badiashile and a rejuvenated Raheem Sterling, the Chelsea manager was a
bundle of nerves throughout what turned out to be a comfortable victory in the end.

But while the lack of cutting edge that has become a hallmark of the Todd Boehly-era in west London still looms large as he prepares for his first return to
table-topping Tottenham on Monday night, Pochettino could take heart from Cole Palmer’s brilliant performance as the former Manchester City forward helped to
dispatch Jon Dahl Tomasson’s inexperienced side.
</item 126>

<item 127>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
Sniffing opportunity, China’s USD fund managers, still anchored in the Middle Kingdom, will likely follow them to the neighboring country or any other market
that will help hedge against uncertainties presented at home and abroad.
</item 127>

<item 128>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
📸 - The official VAR image, offside! No 2-0! pic.twitter.com/Md6DIzmAVe — 𝐀𝐅𝐂 𝐀𝐉𝐀𝐗 💎 (@TheEuropeanLad) November 6, 2023

Destiny Udogie escapes red card for bad tackle

Tottenham were lucky to remain with 11 players in the 18th minute, as Destiny Udogie went in with a horrible two-footed tackle on Raheem Sterling out wide.

Udogie would see yellow initially from Michael Oliver, but there was a subsequent VAR check to review for a possible red card, and for good reason. Udogie's
tackle was extremely dangerous, as he lunged in with a leg-breaker.

Ultimately, the Tottenham defender would escape without further punishment for one reason: he missed.
</item 128>

<item 129>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our
Privacy Policy . We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

But the Swedish goalkeeper was at fault when Chelsea finally found the goal they were looking for, palming Gallagher’s cross after he had combined with Palmer
straight to the feet of Badiashile and he calmly sidefooted home.

Blackburn’s supporters then felt aggrieved when a Callum Brittain cross struck Gallagher’s trailing arm but once again Robinson waved away strong appeals for a
penalty.

The visitors showed they had no intention of surrendering without a fight when Harry Leonard caught Axel Disasi napping and raced onto a long ball at the start
of the second half, only to curl his shot wide of the post. Not for the first time, Robert Sánchez was then far too casual as the Chelsea goalkeeper’s pass was
almost intercepted.
</item 129>

<item 130>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
This began the race to confirm Hayes had been selected as the USWNT head coach.

Talks between U.S. Soccer and Hayes’ representatives continued even after Chelsea’s press release. The federation’s board convened late on Saturday, Nov. 4 to
approve the selection, even without the final details of the contract settled or signed.

At the end of it all, the sides have agreed to a deal that will make Hayes the highest-paid women’s football coach in the world — though her salary is not tied
to equal compensation with Berhalter. While her salary is in the same range as the USMNT head coach, it’s thought to be a reflection of the market value for
Hayes. With reports that Chelsea was prepared to quadruple her salary to keep her, Hayes herself danced around the details in her first media availability with
the club.

“I believe in private conversations,” she said. “Of course, I’m disappointed to hear things being said in the press.
</item 130>

<item 131>
What USMNT can expect from Julian Nagelsmann, Germany in first match for new manager (Sporting News, 2023-10-06T20:56:33+00:00)
Bayern Munich have their first game back against Mainz on Saturday, as does much of the Bundesliga.

"I don't know if I'd be interested in playing against Mexico in America before [the Euros hosted] in Germany," said Bayern Munich manager Thomas Tuchel prior to
the international break. "I don't know if anyone can explain this in a way that I can understand. I don't know who decided it, but it has been decided.

"There is a difference between a busy schedule and everything away from home and in different time zones. This is at the end of the endurance. No coach in the
world at this level will say otherwise."

"I don't understand the trip to the USA — for a variety of reasons," said former Germany international Lothar Matthaus to German outlet Bild back in the summer.
"I would have tried to create a good atmosphere in Germany before the Euros.
</item 131>

<item 132>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Bauer, an assistant journalism professor at the University of Alabama who studies conservative media. “An entire new kind of ecosystem of Covid deniers and
skeptics overlapped with right-wing media and were citing and drawing heavily upon The Epoch Times.”

The Epoch Times’ subscription page began hosting glowing testimonials from Steve Bannon, Glenn Beck and the far-right Arizona congressman Paul Gosar. The
organization became a reliable source for misinformation around Covid, its treatments and the vaccines.

The Epoch Times was also an early and aggressive promoter of election misinformation, according to the Election Integrity Partnership, a coalition of
researchers that documented misinformation and the 2020 vote. The group cited the news organization as a “repeat spreader” of false and misleading voter fraud
stories as well as a major promoter of debunked conspiracy theories around Dominion voting machines and the “Stop the Steal” movement, aimed at overturning the
election results. Months after the election, The Epoch Times refused to acknowledge the results.

With the new bedfellows came a new revenue stream.
</item 132>

<item 133>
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
</item 133>

<item 134>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
(We’ve covered the topic extensively here and here.)

Chinese startups have a long history of going abroad, and every wave has assumed its own approach. Previously, many companies would venture out only after
succeeding in China. These days, more are eyeing global expansion from day one, sometimes even skipping their home market.

Many in the current generation of globalizing Chinese founders have studied or worked overseas. Captivated by the Chinese internet’s rapid growth, they returned
home in the late 2010s to join the likes of Tencent, Baidu, Alibaba and ByteDance. Having gained an insider’s look into Chinese tech titans, they set out on
their own entrepreneurial journey with the hope of becoming the next Jack Ma, the founder of Alibaba.

In China, they are called haigui, or those who “return from overseas,” a homophone of “sea turtles.” Their dreams started to crumple following the fall from
grace of Ma, whose Ant Group and Alibaba became prominent targets of China’s tech crackdown.
</item 134>

<item 135>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
Late last month, Robinhood — the tech company best known for democratizing investing in the U.S. — finally took its first step into international (and European)
territories, opening an office in the U.K. (and just today launching crypto trading in the EU on the back of that). Other players out of the U.K. market with
clear European ambitions include Freetrade and Lightyear.

And just yesterday, Scalable Capital’s biggest rival among startups, Trade Republic, secured a full banking license from the European Central Bank. The latter,
backed by Sequoia among others and last valued at $5.3 billion back in June 2022 (via PitchBook), said it will use the new license to launch more savings and
investment products — a move that will lay the gauntlet down for Scalable to figure out if, and how, it will level up.

For now, Scalable Capital is holding steady and not pursuing a license itself, said Podzuweit.
</item 135>

<item 136>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
“This is a huge honor to be given the opportunity to coach the most incredible team in world football history,” she said in a statement on Tuesday. “The
feelings and connection I have for this team and for this country run deep. I’ve dreamed about coaching the USA for a long time so to get this opportunity is a
dream come true. I know there is work to do to achieve our goals of winning consistently at the highest levels. To get there, it will require dedication,
devotion and collaboration from the players, staff and everyone at the U.S. Soccer Federation.”

Looking ahead for the USWNT

Hayes’ appointment will have an immediate impact, even if she’s not immediately present. The particulars around timing and the plan moving forward have been one
of the areas of discussion between Hayes and her representatives, Chelsea and U.S. Soccer that has continued through the start of November.
</item 136>

<item 137>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
Previously he has never got more than seven. Where is this coming from? Partly from the fact that opponents have still not quite cottoned on to McTominay’s goal
threat, those late runs to the far post, the blur on the edge of the 18-yard box that you don’t spot until it’s too late. But partly, too, it is a function of
how Ten Hag is using him.

Erik ten Hag (right) and Mitchell van der Gaag, his assistant, talk tactics during the game. Photograph: Ash Donelon/Manchester United/Getty Images

Unlike his previous more conventional midfield roles, these days McTominay basically has a licence to create overloads wherever he finds them. Against low
blocks and structured defences – and nobody is remotely accusing Chelsea of possessing one of those – he provides the extra body in a tightly marked penalty
area.
</item 137>

<item 138>
Another cruel comeback sees Newcastle perish in group of death (The Independent - Sports, 2023-12-13T22:16:07+00:00)
Christian Pulisic’s equaliser threatened to condemn them to the Europa League. Samuel Chukwueze’s winner instead meant that spot goes to AC Milan. The group of
death went down to the dying minutes, but Newcastle have perished. They had savoured a return to Europe but there will be no continental trips for them in the
spring of 2024.

And, after Kylian Mbappe’s controversial 98th-minute leveller in Paris, they can rue the loss of another lead. Once again, they may feel entitled to believe
they should have won, but for different reasons. For much of the night, they were rampant and had Milan reeling. Yet, last season’s Champions League
semi-finalists hung in the game, scored twice and hit the woodwork twice more. For Newcastle, a third consecutive defeat may come with the sense that their
injuries came at a cost.
</item 138>

<item 139>
England choose survival over oblivion and a chance of summer trip to France | Jonathan Liew (The Guardian, 2023-12-01T22:57:40+00:00)
These are issues not so much of tactics but cohesion and energy: the timing of runs, the sharpness required not just to anticipate where the ball is going to
be, but actually get there. You can still chase when you’re running on fumes, but to create: this needs an idea and a vision, the clarity of mind to see the
picture before it has materialised.

skip past newsletter promotion Sign up to Moving the Goalposts Free weekly newsletter No topic is too small or too big for us to cover as we deliver a weekly
roundup of the wonderful world of women’s football Privacy Notice: Newsletters may contain info about charities, online ads, and content funded by outside
parties. For more information see our Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see
our Privacy Policy . We use Google reCaptcha to protect our website and the Google Privacy Policy and Terms of Service apply.
</item 139>

<item 140>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
Having played his part in Badiashile’s opening goal in the defender’s first appearance of the season with a cheeky nutmeg to combine with Conor Gallagher from a
quickly-taken corner, Palmer was also involved in Sterling’s goal that sealed this victory in the second half.

Quick Guide Carabao Cup quarter-final draw Show Newcastle will travel to Chelsea in the quarter-finals of the Carabao Cup after knocking out both Manchester
clubs. Eddie Howe's side followed up their victory over City with a 3-0 win over United at Old Trafford with goals from Miguel Almirón, Lewis Hall and Joe
Willock. The Magpies will now face five-times winners Chelsea, who beat Championship Blackburn thanks to goals from Benoît Badiashile and Raheem Sterling at
Stamford Bridge. West Ham's reward for a 3-1 victory over Arsenal is a trip to Anfield to take on Liverpool, who edged out Bournemouth 2-1 thanks to Darwin
Núñez's superb winner, while Everton will play Fulham.
</item 140>

<item 141>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
But he also pops up in the channels, on the wing, either supporting the man in possession or offering himself for the quick switch of play.

Great times for a great guy. But, of course, if you commit a midfielder to this role, then you leave gaps elsewhere. One of the reasons Chelsea found it so easy
to play through United was that, with the forwards pushed high and McTominay as the secret sauce in the final third, there were open spaces every time they
played through the press. Chelsea’s goal was a case in point: two simple vertical passes straight through the centre via Mykhailo Mudryk to Cole Palmer, passes
that McTominay could see coming but could do precious little to stop.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties.
</item 141>

<item 142>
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
</item 142>

<item 143>
Pochettino looks past James mistake and stakes future on his ‘Chelsea DNA’ (The Guardian, 2023-10-20T21:30:28+00:00)
It was the moment when Reece James simply could not handle the frustration. Named by Mauricio Pochettino as the Chelsea captain, James had not played since the
opening weekend draw with Liverpool at Stamford Bridge when he injured a hamstring. Now, he seethed from the sideline as his team lost 1-0 at home to Aston
Villa, a game in which his replacement, Malo Gusto, was controversially sent off.

It was 24 September, Chelsea’s second home Premier League defeat on the spin after the one against Nottingham Forest and they were booed off again. James would
lose his cool with an official in the tunnel and, when a Football Association charge was announced three days later for abusive conduct, it felt like only a
matter of time before he was given a one-match ban.

It did not come in time for Chelsea’s visit to Fulham on 2 October, when James was still injured. That would have been too simple.
</item 143>

<item 144>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
There are no signs that USD funds’ dealmaking in China will bounce back to its heights in the foreseeable future. The PitchBook report predicts that VC activity
with U.S. participation in China during 2023 will hit a nine-year low, followed by a decade low in 2024. Many Chinese general partners have already been
sourcing capital from the Middle East, which might eventually limit the impact of U.S. investors’ pullback. But the question is whether Chinese tech firms, now
under a new stringent regulatory regime, can deliver the same level of strong growth and returns they experienced in the previous laissez-faire era.

If the U.S. market turns out to be too challenging to penetrate due to competitive and geopolitical factors, there are still other markets to explore. Japan,
known for its openness to new technologies, has been particularly popular among China’s SaaS startups venturing abroad.
</item 144>

<item 145>
Leaky defence ‘isn’t good enough’ and ‘scars’ grow from throwing away leads – It’s all going wrong for Manchester United in Europe (TalkSport,
2023-11-29T23:40:49+00:00)
"So I think there's a lot of question marks in the performances and the way they're going about things at the moment but balance for me is one of the key
aspects that they've got to really find.

"We mentioned in commentary, scars from throwing away leads, those are hard to get away, you've got to really manage games and he mentioned that himself Bruno,
you've got to go out managing games correctly.

"They've got to do that not over one or two or three games, they've got to do that over a period of games now so they can erase those scars that they've created
and they'e grown through bad results and throwing away leads, especially in Europe."
</item 145>

<item 146>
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
</item 146>

<item 147>
Pochettino looks past James mistake and stakes future on his ‘Chelsea DNA’ (The Guardian, 2023-10-20T21:30:28+00:00)
Mauricio Pochettino said he made Reece James Chelsea captain because of ‘his personality, his leadership, the respect he has from the club’. Photograph: Darren
Walsh/Chelsea FC/Getty Images

There is a reason why Pochettino calls Arteta “family”. They joined PSG at the same time, early 2001; Pochettino was 28, Arteta 18. They hit it off immediately,
Pochettino wowed by Arteta’s charisma and his reading of the game. “Already, he was a coach,” Pochettino said, and he has no qualms with what some perceive as
Arteta’s histrionic touchline behaviour.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties.
</item 147>

<item 148>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
There will be a team from the English Football League in the semi-finals with League One Port Vale hosting Championship Middlesbrough. PA Media

Draw Everton v Fulham; Chelsea v Newcastle; Port Vale v Middlesbrough; Liverpool v West Ham. Ties to be played week commencing 18 December. Was this helpful?
Thank you for your feedback.

Reece James was also a constant menace to Blackburn’s defence as he started for the first time since the opening day of the season on his return from injury and
Pochettino admitted he is delighted to have his captain back.

“He is one of the best full-backs in the world and to have been without him for so long has been difficult,” he said. “But we need to be careful and little by
little he will get back to full fitness.”
</item 148>

<item 149>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
This team is relatively young. They are scrappy. The fact that they have been there before gives them a chance. I think the quarterback is growing.”

• Cincinnati Bengals: Can Joe Burrow hold up for a full season?

What I think: Burrow is looking healthier over the past two weeks. The bye week comes at a great time for Burrow to get even healthier, but check out the
schedule on the other side: San Francisco, Buffalo, Houston, Baltimore, Pittsburgh and Jacksonville. Cincy still has a second game with the Steelers, plus games
against Kansas City and Cleveland. I’m worried Burrow will wear down against these defenses.

Exec comment: “You cannot always expect Joe Burrow to create magic with a bottom-half offensive line. The line is my concern all the way.”

Advertisement

2. Are teams sometimes going too far playing to win? The Eagles come to mind after falling 20-14 to the Jets.
</item 149>

<item 150>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
“There are a lot of new things for the boys to consider and that takes time. We had a good pre-season and I loved the steps we made there but the rest we have
learned during the season. During the season you are massively influenced by results. The difference when we win a game – and it’s not a problem for me – is I
have to make players aware of things that are not right yet. It is a different feeling if you lose or draw a game. It’s been two weeks since we played a
football game together so it’s not possible to work by looking at the Brighton game any more. We have to make sure we are ready for this one.”

After the trials at Tottenham and the frustration at Brighton, Klopp needs Liverpool to embrace the intensity of the Merseyside derby when they arrive home.
</item 150>

<item 151>
Chelsea and England star Cole Palmer: ‘The most annoying thing about moving down south? The traffic’ (The Independent - Sports, 2023-11-15T22:32:05+00:00)
Sign up to Miguel Delaney’s Reading the Game newsletter sent straight to your inbox for free Sign up to Miguel’s Delaney’s free weekly newsletter Please enter a
valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our
privacy notice Thanks for signing up to the

Football email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

Cole Palmer is a man on the move, from Manchester City to Chelsea, from perennial substitute to pivotal starter, from England Under-21 player to, perhaps, a
senior international. It has been a few months of swift change. He is trying to get used to new surroundings, having swapped south Manchester – in his native
Wythenshawe – for the South.

“The most annoying thing? The traffic, that’s the biggest thing for me. Everything else I am enjoying.
</item 151>

<item 152>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
Man United subs (12): To be confirmed

Ben Chilwell remains unavailable for Chelsea and Malo Gusto has been missing with a knee injury, but fellow defender Reece James is available again after
suspension, as is Marc Cucurella.

Romeo Lavia and Christopher Nkunku are likely to still be sidelined and Conor Gallagher is banned after receiving two yellow cards against Brighton. Carney
Chukwuemeka, Trevoh Chalobah and Wesley Fofana are out.

Chelsea lineup (4-3-3, right to left): Sanchez (GK) — Disasi, Silva, Colwill, Cucurella — Sterling, Fernandez, Caicedo — Mudryk, Palmer, Jackson.
</item 152>

<item 153>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea have a THIRD goal disallowed as Sterling is offside 🤯 pic.twitter.com/brMes6qQQ7 — Mail Sport (@MailSport) November 6, 2023

Reece James avoids red card despite elbow to Destiny Udogie

While two Tottenham defenders escaped an early shower earlier in the match for incidents that could have potentially seen them off, Chelsea also had a player
avoid further punishment just before halftime.

Reece James caught Destiny Udogie in the face with a trailing elbow while challenging for a bouncing ball in the air. Referees have been strict with incidents
such as these, and it was surprising to see James get away with just a yellow card.

The incident was indeed reviewed, but the VAR official did not ultimately advise a check for Michael Oliver.
</item 153>

<item 154>
Is the Coverage on Taylor Swift and Travis Kelce’s Romance Nothing but Hype or a Pivotal Shift in NFL’s Century-Old Game Plan Towards Global Recognition?
(Essentially Sports, 2023-10-25T21:30:41+00:00)
$28 billion. And just like that, their target will be met.

USA Today via Reuters NFL, American Football – Taylor Swift reacts while sitting next to Donna Kelce watching the Kansas City Chiefs vs Chicago Bears game
during the first half at GEHA Field at Arrowhead Stadium, Kansas City, Missouri, USA | Image Credits: Denny Medley-USA TODAY Sports/Reuters

And while analysts like Stephen A. Smith may go around telling people they should be embarrassed of themselves for getting so invested in someone else’s
relationship, it is good business for the NFL. TMZ reported that #87’s jersey sales skyrocketed 400% and his Instagram followers by 276%. Yahoo Finance reported
a 53% rise in viewership among teen girls. Who would have thought in their wildest dreams that the NFL would manage to rope in this part of the population? The
October 1 matchup between the Chiefs and the Jets drew 27 million viewers.
</item 154>

<item 155>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
The number of deals nearly halved to 595, and the share of deals with U.S. investor participation dropped to 18.2% in 2022 after hovering above 30% for half a
decade.

The scaleback is most notable in prolific investors like Sequoia Capital China, which recently changed its name to HongShan after splitting off its China
operation. Despite its proactive move to decouple, Sequoia still faces scrutiny from the U.S. government over its decades of activity in China. For the first
three quarters this year, HongShan completed just 47 deals, compared to 99 deals in the same period of 2022, according to Crunchbase data.

The reversing turtles

As China’s domestic investment appeal wanes, some investors start to look for opportunities beyond its borders. Rather than a complete departure, they are
merely following the footsteps of Chinese talent who have already embarked on global expansion. (We’ve covered the topic extensively here and here.)
</item 155>

<item 156>
Man United vs Chelsea final score, result and highlights as Scott McTominay brace gives Ten Hag vital win (Sporting News, 2023-12-06T23:27:00+00:00)
"I had to set some standards"



Erik ten Hag claims there was not a good culture among staff and players before he joined Man United 😬pic.twitter.com/DJWe42mDXY — Sky Sports Premier League
(@SkySportsPL) December 5, 2023

Man United vs Chelsea lineups

Midfielder Casemiro and defender Lisandro Martinez remain out for Manchester United, while Christian Eriksen may not return in 2023.

Mason Mount missed United's defeat at Newcastle United on Saturday and Jonny Evans has not played for almost a month because of a thigh issue. Amad Diallo and
Tyrell Malacia have long-term injuries.

Man United lineup (4-2-3-1, right to left): Onana (GK) — Dalot, Maguire, Lindelof, Shaw — Amrabat, McTominay — Antony, Bruno Fernandes, Garnacho — Hojlund.
</item 156>

<item 157>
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
</item 157>

<item 158>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
Chelsea were given a penalty and Tottenham went down to 10 men. #TOTCHE pic.twitter.com/sOzTrxgBzm — NBC Sports Soccer (@NBCSportsSoccer) November 6, 2023

Watch in UK:

"AMID FRENZY AND FURY!" 🤯



Cole Palmer levels for Chelsea as Cristian Romero sees red! 🟥 pic.twitter.com/1oULwk1uOP — Sky Sports Premier League (@SkySportsPL) November 6, 2023

Nicolas Jackson goal disallowed for offside

Chelsea would see a third goal of the half disallowed as Nicolas Jackson put the ball in the net on 37 minutes but Raheem Sterling was offside in the buildup
just past the midfield stripe. There's very little argument to be had here, and the game played on.

While it was a decision that featured little, if any, controversy, it added to the mayhem of the half and contributed to the game's overall narrative.
</item 158>

<item 159>
Man United vs Chelsea head to head record, all-time results between Premier League giants (Sporting News, 2023-12-05T20:30:03+00:00)
Chelsea have won the Champions League and Europa League twice each, while United have won the former trophy three times and the latter once.

United's tally of 12 FA Cup triumphs is eight more than Chelsea have claimed, but both sets of supporters will be hoping their teams can become superpowers
again after barren periods by their 21st-century standards.

The rise of mega-wealthy Manchester City to become arguably the best team in the world has not helped, and nor has Liverpool's resurgence under Jurgen Klopp.
United finished well off the pace albeit in a respectable third at the end of 2022/23, a season in which Chelsea came 12th – their lowest final position for 29
years.
</item 159>

<item 160>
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
</item 160>

<item 161>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Emma has endorsed Twila, she will be a key part of Emma’s staff when she arrives and moving forward, and we are excited for what’s to come with our USWNT
program.”

GO DEEPER How Emma Hayes' winning ways at Chelsea can benefit USWNT on the field

It’s still an extremely tight turn for the Olympics, with 18 days for Hayes to get situated with the team ahead of the tournament, between the two international
windows from May 27 to June 4, then July 8 to 16. The Olympic tournament will start on July 25.

Advertisement

There are, of course, logistical questions about roster selection over the next few months. Some of those may be answered relatively soon, with the roster for
the upcoming camp that begins at the end of the month imminent. The greater challenge will likely be ongoing player evaluation over the next six months, at a
time of great transition within the squad. The specifics of how that will work without Hayes’ involvement remain a mystery.
</item 161>

<item 162>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
It was achieved in the commanding 3-0 defeat of an in-form Aston Villa early last month, a performance that carried echoes of Liverpool at their dominant best
under Klopp, but other highlights, even in victory, have been interspersed with lapses. The manager believes some instability is inevitable given this summer’s
midfield rebuild.

“Yes it is [a factor] but we’ve also changed between games quite a lot because of the amount of games and we’ve been interrupted by international breaks twice
now,” he said. “If it is a more settled team it doesn’t make that much of a difference because we are much more used to each other and that is not the case yet.
As a group we have to become consistent but you do it step by step.

“It is not too long ago that we had the problem of performing on a really high level until we didn’t perform at all any more; we were 1-0 or 2-0 up in a game
and all of a sudden we came under pressure. Crazy.
</item 162>

<item 163>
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
</item 163>

<item 164>
Manchester divided as ten Hag pressure mounts after United Hammered, Ange-ball pays off again as Spurs sink Everton (The Roar | Sports Writers Blog,
2023-12-23T21:19:19+00:00)
Stream LIVE, or on-demand after, here ???? https://t.co/09W1bq24Ur#OptusSport #PL pic.twitter.com/IcKGdmJv4O — Optus Sport (@OptusSport) December 23, 2023

Manchester United legend Peter Schmeichel lashed the team’s lack of a plan and blasted them for looking slow against the Hammers.

“It was just in many ways irrelevant. There was no plan to it,” he said. “West Ham got an easy win which is a little bit silly to say.

“When I look at the team, I don’t know what the identity of the team is. What is the style of play, what’s the plan?
</item 164>

<item 165>
City old boy has final say for Chelsea in eight-goal thriller, supreme Salah leads Liverpool surge (The Roar | Sports Writers Blog, 2023-11-12T20:48:50+00:00)
Former Manchester City player Cole Palmer has scored a penalty in the fifth minute of stoppage time as Chelsea came back to claim a 4-4 with the defending
Premier League champions in a stunning match at Stamford Bridge.

Palmer left City for Chelsea in a deal worth around $A82 million in September and showed supreme composure to fire past Ederson in the dying stages.

Rodri had looked like securing a win for Pep Guardiola’s team with a deflected effort with four minutes left of regulation time.

Facebook Twitter Whatsapp Reddit Email Share

But referee Anthony Taylor pointed to the spot when Ruben Dias slid into substitute Armando Broja in the box and, after a delay, Palmer swept his shot into the
corner to stop City moving three points clear at the top.

'I'm not going to say I work on them, because I don't. I just trust in my natural abilities' ????



He scores from the spot in the 95th minute. Then drops this in his post-match interview.
</item 165>

<item 166>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The baseball season for the New York teams didn’t turn out to be their most successful one. Both the New York Mets and the New York Yankees failed to make it to
the playoffs and came under scrutiny as the highest spenders in the league. But the level of accounting has come higher for the 27-time winners because of the
highest expectations. The management has comprehended the situation and is actively seeking to make changes for the 2024 season. Be it trimming the squad and
releasing a few players, including superstar Gleyber Torres, they look to bring about changes. But given that they are already short on options, it brings up
the question: Is the move justified?

America’s Favorite Video Today

Although it was a decent season for the second baseman, the lack of consistency brought Torres under scrutiny for changes for the upcoming season. Also, given
he is currently in arbitration with the Yankees, it adds to his trade chances.
</item 166>

<item 167>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
That figure was 7.8 in Mahomes’ first year as the starter and has climbed every season since. It’s a testament to the Chiefs’ adaptability, but also a
reflection of plummeting explosive play rates.

Exec comment: “Yeah, it looks harder for them on offense until Mahomes finds (Travis) Kelce on every major third down, every major two-minute play, every major
touchdown. Kansas City has the luxury of their best players being their toughest players. Chris Jones is a very tough player. Kelce is a very tough player.
Mahomes is a very tough player. You wonder why they win the games? Because the games are won by the toughest teams most of the time.”

• Philadelphia Eagles: Has Jalen Hurts regressed? Where are the explosive pass plays?

What I think: Explosive passing is down through most of the league, including for the Eagles.
</item 167>

<item 168>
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
</item 168>

<item 169>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
“We should be proud of this performance.”

Blackburn certainly managed to cause problems for Chelsea even after the hosts made their intentions clear straight from the kick-off when Nicolas Jackson
forced a corner when his shot was blocked. Travis was very lucky not to concede a penalty when he slid in against Sterling after 10 minutes, with no VAR to
overrule what looked like a clear and obvious error from the referee Tim Robinson.

It took a good save from Leopold Wahlstedt to deny James but Blackburn then enjoyed a good period of possession in their opponents’ half. James was inches away
from breaking the deadlock midway through the first half but his shot just eluded the far post before Enzo Fernández forced Wahlstedt to palm away his effort
soon afterwards.

skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties.
</item 169>

<item 170>
Manchester United face Galatasaray with high hopes but bad memories (The Guardian, 2023-11-27T22:30:42+00:00)
skip past newsletter promotion Sign up to Football Daily Free daily newsletter Kick off your evenings with the Guardian's take on the world of football Privacy
Notice: Newsletters may contain info about charities, online ads, and content funded by outside parties. For more information see our Newsletters may contain
info about charities, online ads, and content funded by outside parties. For more information see our Privacy Policy . We use Google reCaptcha to protect our
website and the Google Privacy Policy and Terms of Service apply. after newsletter promotion

“I think that it is important sometimes that you have to go through those moments to realise what it takes. There are elements that happen in a football match
and elements that happen in the buildup to a football match, so you have to experience all those things if you want to be successful.”

The win against Everton on Sunday was defined by two teenagers, Alejandro Garnacho and Kobbie Mainoo.
</item 170>

<item 171>
Chelsea and England star Cole Palmer: ‘The most annoying thing about moving down south? The traffic’ (The Independent - Sports, 2023-11-15T22:32:05+00:00)
He struck in the Community Shield and the European Super Cup for City, against Arsenal and Tottenham for Chelsea. That big-match temperament may equip him for
tournament football in an England shirt. So, too, his nerveless penalty-taking.

Palmer in training at St George’s Park this week (PA)

He has, in effect, anointed himself as the spot-kick taker for the £1bn team, taking the ball at Turf Moor to open his Chelsea account. “It was just an in-game
thing, really,” he said, with a matter-of-fact stance. “Once I scored at Burnley, I just thought: ‘I’ll take them’.” If penalties have been the English disease,
Palmer has no hesitation when asked if he would be willing to come off the bench as a specialist from 12 yards for a shootout. “Yeah, I would be,” he said.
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
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Soccer that has continued through the start of November.

Unless the situation changes drastically, Hayes will only have two camps, including four friendlies, with the USWNT ahead of the 2024 Olympics in Paris. She’ll
miss three international windows between Tuesday’s announcement and her planned start date, including the 2024 CONCACAF Gold Cup in February and March.

U.S. Soccer has a plan in place for the transition. Current interim head coach Twila Kilgore will continue in the role through May and will remain as a
permanent assistant coach under Hayes after the swap is complete. U.S. Soccer said that Kilgore and the rest of the technical staff are working on a handoff
plan for Hayes.

“This is a unique situation, but the team is in safe hands with Twila,” Crocker said. “Her stewardship will be crucial during this period as we are focused on
success at the Olympics.
</item 173>

<item 174>
Yankees Gear Up for 2024 Season After Horrendous Year, But Could Letting This Star Go Spell Another Big Mistake? (Essentially Sports, 2023-10-10T22:30:19+00:00)
The Yankees are seeking a shift in their strategy, which has exceeded their initial expectations. This shift encompasses alterations in both offensive and
defensive personnel, and surprisingly, it involves Gleyber Torres. Although it is a reboot button from Brian Cashman for a better 2024, should the Yankees
refraining from including Torres? The answer is simple: they should indeed because of his worth as a player. It may sound huge as they expect Torres to earn $15
million, but it is not a big ask for the multibillion-dollar Yankees. The 2009 champions can easily fulfill this request without constraining their spending.

ADVERTISEMENT Article continues below this ad

Plus, Torres is the sole option for the Yankees at second base. With limited options available in the market, the team is in the circumstances to spend more.
And if the Yankees are for other infielders, they may have to reshuffle to make their place in the squad.
</item 174>

<item 175>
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
</item 175>

<item 176>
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
</item 176>

<item 177>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Chelsea Women had created a frenzy. On Nov. 4, the English club released a statement saying their coach Emma Hayes was leaving at the end of the season to
“pursue a new opportunity outside of the Women’s Super League and club football.” Hayes had just entered her second decade in charge of the club, and few knew
where she would land next.

Advertisement

That same day The Athletic, among others, reported that Hayes’ next job would be with the U.S. women’s national team, leading a four-time World Cup and Olympic
gold medal-winning program into a new era. On Tuesday, U.S. Soccer made her appointment official.

Hayes, who previously won six WSL titles in England, will become the 10th full-time coach of the U.S., but not until her final season with Chelsea is complete
next May.
</item 177>

<item 178>
Erik ten Hag could pay the price for Manchester United’s incompetent Champions League campaign (The Independent - Sports, 2023-12-12T22:36:20+00:00)
There was not even the sense of heroic failure that accompanied their quarter-final exit to Bayern in 2010. There was just crushing failure. Because it wasn’t
Bayern who eliminated them. It was Galatasaray, who won at Old Trafford and scored six goals over 180 minutes against United. It was FC Copenhagen, who
qualified instead of them. Rasmus Hojlund’s former club will be in the last 16. His current one won’t. Copenhagen will be the anomalies in the draw, the
outsiders with the spot that had seemed reserved for United.

Manchester United’s defeat means they miss out on a spot in the Europa League (PA)

Instead, they are cast out of continental competition altogether. Europe’s sinking superpower have become just the fourth English team to prop up a Champions
League group when it concluded. There was something predictable about the manner of their demise; their defence was unlocked by Harry Kane, with a lovely flick.
</item 178>

<item 179>
Ten Hag’s gamble pays off against Chelsea as McTominay steals show | Jonathan Liew (The Guardian, 2023-12-06T23:45:56+00:00)
United fans will no doubt note the rich irony in the fact that these days McTominay is basically doing the job they once paid Paul Pogba to do. Marauding
midfield engine and late-running goal threat; the all-action superhero who can chip in with 10 goals a season and pull off slide tackles that make the highlight
reels. It never quite worked out for Pogba at United, largely – if you believe his most vehement critics – on account of his hair. McTominay is a different kind
of player with a different kind of skillset. But for all the undoubted leadership qualities of Bruno Fernandes and Harry Maguire, tactically it is McTominay
running the show right now: a development with numerous interesting consequences.

Here he scored his fifth and sixth goals of the season. Previously he has never got more than seven. Where is this coming from?
</item 179>

<item 180>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Undeterred, The Epoch Times pivoted to video, specifically YouTube, spending millions on internet-infamous ads featuring Roman Balmakov, a former Epoch Times
delivery person who now hosts the online show Facts Matter. In the ads, Balmakov rails against the mainstream media, communism and the persecution of Trump.

The Epoch Times also revisited a tried-and-true strategy that the original anti-communism newspaper had been built on — free physical copies. Instead of boxes
on street corners, this time The Epoch Times printed and distributed unsolicited special editions of the paper from California to the Carolinas to the U.K. In
Philadelphia alone in 2020, the company mailed 280,000 free copies of its newspaper, “to increase subscription,” according to tax documents.

The aggressive online and real-life marketing campaigns paid off. The group reported $76 million in subscription revenue in 2021, compared to nearly $7 million
in 2019.
</item 180>

<item 181>
Liverpool enjoy home comforts but Dyche’s Everton offer derby danger | Andy Hunter (The Guardian, 2023-10-20T21:30:28+00:00)
Three points off the top, three goals scored in every Premier League home game, a 100% record in all competitions at Anfield, cruising through the Europa League
group stage and individuals shining; it is fair to say Liverpool have surpassed the pre-season expectations of a new-look team. It is not unreasonable of Jürgen
Klopp, however, to expect much more as the season develops.

“You saw so many teams here growing in the direction we wanted and all became better step by step or the manager had to go,” said Klopp on the demands of his
particular job. “We will try together to get better step by step and show our real face more often than not.”

The 243rd edition of the most played derby in English football offers an ideal opportunity for Liverpool to grant Klopp’s request given the one-sided nature of
the fixture on his watch, regardless of another early kick-off after an international break playing havoc with preparations.
</item 181>

<item 182>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Sporting director Matt Crocker made the final decision to hire Hayes after a search process that began in August, following the team’s surprising exit in the
round of 16 at the World Cup and the subsequent departure of head coach Vlatko Andonovski.

“She has tremendous energy and an insatiable will to win,” U.S. Soccer president Cindy Parlow Cone said in a statement. “Her experience in the USA, her
understanding of our soccer landscape and her appreciation of what it means to coach this team makes her a natural fit for this role and we could not be more
pleased to have her leading our women’s national team forward.”

Though Hayes is seen as one of the world’s top coaches in women’s soccer, the appointment still comes as something of a surprise. Here’s how the deal got done.

Details of the deal

At least part of the surprise surrounding Hayes’ hire – and the six-month runway before she officially takes charge – is down to U.S. Soccer’s own messaging.
</item 182>

<item 183>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
Chelsea’s general manager Paul Green will stay at the club. It is unclear whether any other members of Chelsea’s technical staff are expected to depart.

GO DEEPER What next for Chelsea after Emma Hayes?

The relentless nature of managing a club takes its toll and after what will be 12 years at Chelsea come the end of the season, Hayes, a single parent whose
father died last month, decided that it was the right time for a change, professionally and personally.

Advertisement

“The biggest factors are my son, leaving at the top and giving the club enough time to be able to transition without there being too much disruption,” she said
in her press conference.

The club has received several applications regarding Hayes’ replacement but has not yet started an official recruitment process. She will meet with Chelsea’s
technical directors once a week to create a succession plan and will have a say in who takes the job after her.
</item 183>

<item 184>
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
</item 184>

<item 185>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
Fate of US venture capital in China teeters on uncertainty Tech crackdown in China and US scrutiny drive some of these VCs to look abroad

On a weekday afternoon at Red Rock Coffee, the café known for spotting venture capitalists in Silicon Valley, one is likely to overhear a few conversations in
Mandarin. With China reopening its borders this spring following three years of COVID-19 restrictions, managers of U.S. funds in the country have been flocking
to the Bay Area. While these trips were routine before the pandemic, they have now taken on a fresh purpose of discovering deals beyond China.

USD-denominated funds in China have long been drawing inspiration from Silicon Valley startups, using them as benchmarks for investment targets back home. They
would seek out the equivalents of Facebook, Amazon and Uber on the other side of the Pacific Ocean and hope they become winners in the country’s largely
untapped internet market.

This dealmaking strategy of American funds in China has become less effective in the face of shifting global and domestic landscapes.
</item 185>

<item 186>
Tottenham’s Unbeaten Run Ends With 4-1 Home Loss to Chelsea (Sport Grill, 2023-11-06T22:18:35+00:00)
Palmer eventually stepped up in the 35th minute and Vicario got a touch on the Englishman’s penalty, yet could only deflect it onto the right post, which saw
the ball ricochet into the bottom-right corner to pull the West London visitors level.

Chelsea quickly pushed on after their equaliser against an imploding Spurs defence but failed to find a breakthrough goal before half-time, whilst the hosts
lost Romero’s central defensive teammate – Mickey van de Ven to injury alongside James Maddison in two huge blows.

Tottenham however were lucky to not be down to nine men at the break after Sarr and Colwill came to blows in the tenth minute of injury time, yet Oliver decided
to just yellow card both players than send either player off.

Reece James was then lucky not to be dismissed for Chelsea in the 11th minute of injury-time after he elbowed Udogie in the face, yet VAR deemed it a simple
incident and not a yellow or red card offence.
</item 186>

<item 187>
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
</item 187>

<item 188>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
In November, it will have been a year since the deeply unpopular Glazer family left Manchester United fans rejoicing by announcing they were open to offers for
England’s most iconic football club.

Eleven months on and the saga that, at times has resembled an X-Factor style judges houses audition, may finally be coming to an end as British petrochemicals
billionaire Sir Jim Ratcliffe closes in on a partial takeover.

5 Sir Jim Ratcliffe has an offer on the table for 25 per cent stake of Manchester United Credit: AFP

Ratcliffe’s £1.3billion offer for a 25 per stake in the club he has supported since childhood will be high on the agenda when United’s board of directors meet
on Thursday, but how did we get to this point, what happens next and what could the future look like at Old Trafford?
</item 188>

<item 189>
How U.S. Women’s Soccer Team Lured Emma Hayes Away From Chelsea (The New York Times, 2023-11-15T21:40:47+00:00)
The specifics of how that will work without Hayes’ involvement remain a mystery. It would be understandable for players to feel like they are still auditioning
for an absent director until May rolls around, while still knowing they must perform at the USWNT standard.

Along these same lines, there is at least the suggestion that the federation could be willing to sacrifice coherent preparation for this upcoming Olympic
tournament to focus more on the longer-term project of the 2027 World Cup. That itself represents a marked change from the expectations and pressure of constant
performance and winning that the team is known for.

Is that a good or a bad thing? Perhaps a little bit of both. The USWNT shouldn’t be ruled out of contention for the Olympics by any stretch, but this past
summer’s World Cup did reveal that the problems facing the team are far more foundational than just poor coaching decisions or the strange midfield chemistry.
Balancing realism with the pressure to win feels like a much more sustainable path forward for the USWNT.
</item 189>

<item 190>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
Photograph: Michael Regan/Getty Images

Ensuring a working relationship with the Glazers

For paying an overpriced £1.3bn for his 25% Ratcliffe obtains a major element of control but still the Glazers remain majority owners. The 71-year-old oversees
football policy but these do not exist in a vacuum given that the commercial side affects this and vice versa. Ratcliffe accepts Manchester United have an
impressive revenue-based model that makes the club akin to a cash machine but he is not enamoured of how the money generated is invested – primarily in the
squad. What happens then, for example, if Ten Hag wants a new midfield ace, Ratcliffe agrees but the Glazers cite a downturn in income and thus seek to block
the signing?
</item 190>

<item 191>
Breaking down each VAR intervention from wild first half of Tottenham vs Chelsea officiated by Michael Oliver (Sporting News, 2023-11-06T22:06:19+00:00)
This passage of play was not reviewed by VAR. It's unclear exactly why, but an assumption can be made that the VAR official was likely not aware of the incident
until play had already restarted, at which point he cannot intervene. Those incidents have to be caught before play restarts, which is extremely difficult to do
as the game continues to flow.

🚨| Romero intentionally kicks Colwill but VAR have not checked it. pic.twitter.com/VCfMjmYEWR — CentreGoals. (@centregoals) November 6, 2023

Raheem Sterling goal disallowed

Chelsea were the next to see a goal chalked off, as Raheem Sterling's 21st minute equaliser was nullified on review. The decision came as Sterling's initial
effort, blocked by Pedro Porro, deflected straight back onto the arm of the Chelsea forward.
</item 191>

<item 192>
City old boy has final say for Chelsea in eight-goal thriller, supreme Salah leads Liverpool surge (The Roar | Sports Writers Blog, 2023-11-12T20:48:50+00:00)
Stream LIVE, or on-demand after, here ???? https://t.co/tSmadJ11sr#OptusSport #PL pic.twitter.com/gT55yj7loA — Optus Sport (@OptusSport) November 12, 2023

Chelsea’s third goal eventually came from Nicolas Jackson in the 67th, the striker firing in the rebound after Gallagher’s long shot was parried.

Advertisement

Rodri’s powerful effort from the edge of the box took a big deflection off Thiago Silva to send Chelsea goalkeeper Robert Sanchez the wrong way as the ball flew
into the opposite corner, and City looked home and dry until Palmer’s late intervention.

Wow! It's a massive deflection from a Rodri hit and Manchester City have four! ????



Manchester City won't care. Limbs in the away end at Stamford Bridge.
</item 192>

<item 193>
Chelsea secure last-eight spot after Raheem Sterling sinks Blackburn (The Guardian, 2023-11-01T22:03:18+00:00)
“But we need to be careful and little by little he will get back to full fitness.”

Blackburn’s fortunes since Andy Cole scored the winning goal that saw off Tottenham in the final of this competition more than 20 years ago under Graeme Souness
have seen the Lancashire club drop down to the third tier for a season before coming close to reaching the Championship playoffs in the past two campaigns.

They currently find themselves 12th after an inconsistent start but Tomasson opted against sending out his first-choice team despite Chelsea’s recent
vulnerabilities at home, with the 26-year-old captain Lewis Travis the oldest player he selected.

Benoît Badiashile opens the scoring for Chelsea from close range in the first half. Photograph: Javier García/Shutterstock

“It was the millionaires of the Premier League against the youngsters of the Championship,” reflected the former Denmark forward. “We should be proud of this
performance.”
</item 193>

<item 194>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Especially when you face a defensive coordinator who says, ‘You show me you can beat me throwing the ball outside the numbers — best of luck, and to do that,
you are going to have to take a five-step drop and I’m going to have Myles Garrett chasing you every play.'”

Advertisement

• Kansas City Chiefs: Is the explosive passing game gone for good?

What I think: The Chiefs have never scored less per game on offense through six games or a full season since Patrick Mahomes became their quarterback. They have
also never enjoyed larger average point differentials (9.8 per game), because their defense is so much better. I think the pass offense will become slightly
more explosive as Mahomes gets reps with his receivers, but I’m not expecting a huge shift.

The Chiefs are averaging 9.5 plays per touchdown drive when starting at least 70 yards from the opponent’s goal line, per TruMedia.
</item 194>

<item 195>
England choose survival over oblivion and a chance of summer trip to France | Jonathan Liew (The Guardian, 2023-12-01T22:57:40+00:00)
Sarina Wiegman talks a lot about defending against counterattacks, because this is basically the key to the whole enterprise. Cut off the counter, and with
England’s technical quality they can easily dominate. It is also the essential measure of how the team is functioning as a collective: the efficiency of the
press, the closing of the angles, the command of space. Lineth Beerensteyn’s two goals were the sort England simply were not conceding four months ago.

Mary Earps shows her frustration after conceding a second goal to the Netherlands. Photograph: Tom Jenkins/The Guardian

So England passed the ball around a bit and gave it away a bit and essentially ran around trying to feel normal again, and on countless occasions Kelly or Hemp
would win a first or second ball, look up and see a penalty area empty of white shirts.
</item 195>

<item 196>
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
</item 196>

<item 197>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
All three players left Nice this summer. Newcastle’s sporting director, Dan Ashworth, and Paul Mitchell, Monaco’s sporting director until March, are among those
mentioned in dispatches as a potential Murtough replacement.

Can any CEO make United a best-in-class elite club again?

Blanc, who has an MBA from Harvard, is billed as the “Lionel Messi of business” by Nice’s chief executive, Fabrice Bocquet. At 60 years old Blanc has been the
Juventus CEO and president, CEO at Paris Saint‑Germain and French Tennis, and the executive overseeing the Tour de France. But once he or whoever becomes
Arnold’s successor is in place, it will dawn rapidly that United are a one-off hydra-headed beast of a club which is treacherously difficult to control. And
there is this, too: across town Manchester City have accrued six championships since United’s last in 2013 and boast a commercial operation that leaves
Ratcliffe’s new concern light years behind.
</item 197>

<item 198>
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
</item 198>

<item 199>
The fate of US venture capital in China teeters on uncertainty (TechCrunch, 2023-11-25T09:32:47+00:00)
VC activity with U.S. participation in China during 2023 will hit a nine-year low, followed by a decade low in 2024.

Besides the low-hanging fruit of the diaspora community, Chinese VCs flying in from Beijing and Shanghai have limited avenues to source deals in the U.S.
American startups are courted by a plethora of local investors, let alone the geopolitical risks of accepting Chinese-managed money. These parachuting investors
also run into competition from local investors already tailored to U.S.-China cross-border opportunities, most famously UpHonest Capital.

“VCs thrive on information arbitrage. In the U.S., we don’t really have that same extensive network as at home,” said an investor from the China arm of a global
VC firm who now spends a third of their time abroad.

A transitory phase

Venturing out of China is not a “pivot” for the USD fund managers, said one of the investors we spoke to.
</item 199>

<item 200>
European roundup: Bellingham helps Real Madrid go top while Bayern draw (The Guardian, 2023-09-30T21:17:47+00:00)
If you already have the Guardian app, make sure you’re on the most recent version.

In the Guardian app, tap the Menu button at the bottom right, then go to Settings (the gear icon), then Notifications.

Turn on sport notifications. Was this helpful? Thank you for your feedback.

“After the break, we were more compact and certainly more energetic, hungrier and more determined,” Milan’s coach, Stefano Pioli, told DAZN. “That is a great
sign when playing every three days and it was a fully deserved victory.”

Milan suffered a potential injury blow as the midfielder Ruben Loftus-Cheek limped off in the first half. “It would be a shame if we lost Ruben, he felt a
twinge near the groin area,” Pioli said. “Unfortunately, injuries tend to come when players are in good shape.”
</item 200>
=== END ITEM id=eafb76727767b72e ===
