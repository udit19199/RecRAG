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

=== ITEM id=d361d6f6893d26df ===
Gold sentences and facts:
Sentence 0: McHenry himself has brushed off attempts to take the job more permanently after he was appointed to the role after the unprecedented ouster of McCarthy more than two weeks ago.
  Fact 0.0: McHenry has brushed off attempts to take the job more permanently.
  Fact 0.1: McHenry was appointed to the role after the ouster of McCarthy.
  Fact 0.2: The ouster of McCarthy was unprecedented.
  Fact 0.3: The ouster of McCarthy happened more than two weeks ago.
Sentence 1: Wall Street is also absorbing the ouster of Kevin McCarthy as the speaker of the House of Representatives.
  Fact 1.0: Wall Street is also absorbing the ouster of Kevin McCarthy.
  Fact 1.1: Kevin McCarthy was the speaker of the House of Representatives.
  Fact 1.2: Kevin McCarthy was ousted as speaker of the House of Representatives.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
Loading “We just want to win. We come into the club every day and get better, and we just set ourselves up, so when we come to game day, we know we’ve done
everything, to get the result we want.” Maynard had a tumultuous start to September after his infamous collision with Melbourne’s Angus Brayshaw left the Demon
concussed and him defending himself at the tribunal. With a three-match ban hanging over his head, Maynard feared his dream to achieve premiership glory could
be lost before he beat the charge.

Collingwood’s triumph helped banish the pain of their grand final defeat to West Coast in 2018, when Maynard was unfortunate not to receive a free kick for a
block against Willie Rioli in the same passage that led to Dom Sheed’s match-winning goal. “Everyone knows that was a bizarre and crazy sort of week, mentally
[after the Brayshaw incident],” Maynard said. “I wasn’t going well because of the what-ifs, if I missed this.
</item 2>

<item 3>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
• San Francisco 49ers: What do they have in Purdy?

What I think: Let’s start with what the 49ers do not have in Purdy. They do not have an AFC North-certified, weatherproof Ben Roethlisberger clone able to
overpower the elements, break away from defensive linemen and thrive in the conditions Purdy faced against Cleveland. What they do have is a good, young
quarterback well-suited to run Kyle Shanahan’s offense at a high level by making quick decisions when given time to find open receivers.

Exec comment: “The 49ers knew they needed a good quarterback to win the Super Bowl, and they knew they could help Purdy be that. Give him a great receiving
tight end, two good receivers and a great halfback who fits the system, and they’ll get someone open on every pass play. But then Deebo Samuel gets hurt,
Christian McCaffrey gets hurt, and now we don’t have as many guys open.
</item 3>

<item 4>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
With that, one has to wait and watch who serves as the best fit.

ADVERTISEMENT Article continues below this ad

With the facts broken down, it is a matter of time that the teams narrow down their best options. MLB world will welcome 2024 with high expectations. With new
management, the fans expect teams to come back with great vigor and ferocity.

Watch This Story: Every MLB Team That Has Never Won a World Series
</item 4>

<item 5>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Anti-vaccine activist and presidential candidate Robert F. Kennedy Jr. calls The Epoch Times a daily read, among his most trusted news sources. “They have a
real bias against China, but on other reporting, they’re very courageous and it’s real journalism,” Kennedy said in an interview with NBC News this summer.

In July, Rep. Ralph Norman, R-S.C., recited the history of The Epoch Times into the congressional record. “This is all about one word: freedom,” Norman said.

The Epoch Times has yet to throw its weight behind a candidate for 2024, but heading into the election cycle, it is moving into new and bigger office spaces and
production studios in California, hiring mainstream news veterans who are not affiliated with Falun Gong, and revving up an ad-buying blitz.

“They achieved the goal,” said Brendan Steinhauser, a Texas-based Republican strategist hired by The Epoch Times in 2018 to open doors to conservative
politicians and players.
</item 5>

<item 6>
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
</item 6>

<item 7>
Republicans just dumped Jim Jordan again. They're looking for another speaker candidate (Fortune, 2023-10-18T20:36:54+00:00)
Republican Rep. Jim Jordan failed again Wednesday on a crucial second ballot to become House speaker, the hard-fighting ally of Donald Trump losing even more
GOP colleagues who are refusing to give him the gavel.

Next steps were highly uncertain as angry, frustrated Republicans looked at other options. A bipartisan group of lawmakers floated an extraordinary plan — to
give the interim speaker-pro-tempore, Rep. Patrick McHenry, R-N.C., more power to reopen the immobilized House and temporarily conduct routine business.

What was clear was that Jordan’s path to become House speaker was almost certainly lost. He was opposed by 22 Republicans, two more than he lost in first round
voting the day before.

“We’ll keep talking to members, keep working on it,” Jordan, a founding member of the hard-right Freedom Caucus, said after the vote, vowing to stay in the
race.

The House came to another abrupt standstill, stuck now 15 days without a speaker — a position of power second in line to the presidency — since the sudden
ouster of Kevin McCarthy.
</item 7>

<item 8>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
"That's taking away from true reporters and true journalists. Where were you on the random Tuesday in April in Cincinnati when this team was playing in
Cincinnati? Where were you on a rain delay, and you have to sit in the press box for all of this time? It's ridiculous."

"And then some jackoff comes in at the end of the season that gets a credential, God only knows why. And the clubhouse is a sacred space." Alanna Rizzo went off
on Jake Mintz's clubhouse reporting on MLBN's "High Heat" Thursday. pic.twitter.com/6dooqeLPnh — Awful Announcing (@awfulannouncing) October 12, 2023

Rizzo's comments immediately drew heat from the baseball journalism world, including from Janes, who posted a thread defending Mintz. Janes reported that
cameras and recorders were recording, and that Arcia yelled the comments while they were recording and with more than a dozen reporters around.
</item 8>

<item 9>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
“And, to be honest, maybe 18, after I didn’t get the last list spot at Collingwood, but I’m glad the stars aligned the way they did.” In a twist of fate,
defender Charlie Dean re-fractured his right foot at training, opening another list spot for Collingwood to snatch Markov back from Carlton – and the rest is
history. “Having trained at Collingwood for two months, I felt like I was almost doing the dirty on ‘Fly’ [Craig McRae], going behind his back – I was almost
like a cheater,” he said. “He was very respectful and understanding, and it probably allowed me to open myself up and be vulnerable to that football club. I’m
super grateful for them showing interest in me, in the first place.

“I know I’ve signed with [Collingwood] and on the dotted lines, I’ve agreed to hate Carlton, but there’s a bit of me that is really grateful and appreciative to
them.”
</item 9>

<item 10>
Republicans just dumped Jim Jordan again. They're looking for another speaker candidate (Fortune, 2023-10-18T20:36:54+00:00)
“We have a chance today to end that chaos, end that uncertainty,” Cole said.

He said that Jordan was not a “shrinking violet” but someone who could lead the House.

Democratic Rep. Pete Aguilar of California nominated Jeffries, noting the Democratic leader continues to win more votes and is the best choice to move the
country forward.

“The country cannot afford more delays and more chaos,” Aguilar said.

Jordan had relied on backing from Trump, the party’s frontrunner in the 2024 election to challenge President Joe Biden, and groups pressuring rank-and-file
lawmakers for the vote, but it was not enough.

Flexing their independence, the holdouts are a mix of pragmatists — ranging from seasoned legislators and committee chairs worried about governing, to newer
lawmakers from districts where voters back home prefer President Joe Biden to Trump.

Some Republicans resent being pressured by Jordan’s allies and say they are being threatened with primary opponents if they don’t support him as speaker. Others
are simply upset at the way the whole process has dragged out.
</item 10>

<item 11>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
Houston won the 2022 World Series and two pennants while the 74-year-old was in charge. Despite the starry possibilities of winning, the Texas Rangers defeated
the Astros in the ALCS 2023.

With that seat now waiting to be warmed up, the future manager would manage a seasoned roster that appears ready to make another push at winning a World Series
after winning six of the previous seven AL West championships. However, given Luis Garcia’s Tommy John surgery and Lance McCullers Jr.’s forearm surgery, the
starting pitchers are expected to be shaky.

That said, there are some obvious options available to replace Dusty. One of the most sensible picks for a smooth transition would be Joe Espada, age 48. Since
2018, he has been the bench coach for the Astros. Baker relied on him in the dugout throughout his productive tenure as manager of Houston.
</item 11>

<item 12>
Republicans dump Jim Jordan as House Speaker nominee, leaving Congress in crisis yet again (Fortune, 2023-10-20T19:10:22+00:00)
Tom Cole, R-Okla.

“That’s what normal majorities do. What this majority has done is prove it’s not a normal majority.”

What was clear was that Jordan was refusing to step aside, appearing determined to wait out his foes even as his path to become House speaker was all but
collapsing.

Many view Jordan, a founding member of the hard-right House Freedom Caucus, as too extreme for a central seat of U.S. power, second in line to the presidency.

“One thing I cannot stomach or support is a bully,” said a statement from Rep. Mariannette Miller-Meeks, R-Iowa, who voted against Jordan on the second ballot
and said she received “credible death threats.”

Democratic Leader Jeffries reiterated that his party was “ready, willing and able” to partner with more traditional Republicans on a path to re-open the House
—- particularly as Congress is being asked to consider President Joe Biden’s aid package for Israel, Ukraine and other needs.
</item 12>

<item 13>
Republicans dump Jim Jordan as House Speaker nominee, leaving Congress in crisis yet again (Fortune, 2023-10-20T19:10:22+00:00)
Don Bacon, R-Neb.

For more than two weeks the stalemate has shut down the U.S. House, leaving a seat of American democracy severely hobbled at a time of challenges at home and
abroad. The House Republican majority appears to have no idea how to end the political turmoil and get back to work.

With Republicans in majority control of the House, 221-212, any candidate can lose only a few detractors. It appears there is no Republican at present who can
win a clear majority, 217 votes, to become speaker.

In fact, the hard-charging Judiciary chairman lost rather than gained votes despite hours spent trying to win over holdouts, no improvement from the 20 and then
22 Republicans he lost in early rounds this week.

Friday’s vote was 194 for Jordan, his lowest tally yet, and 210 for Jeffries, with two absences on each side.

“He doesn’t have the votes to be speaker,” Rep.
</item 13>

<item 14>
Republicans dump Jim Jordan as House Speaker nominee, leaving Congress in crisis yet again (Fortune, 2023-10-20T19:10:22+00:00)
“He doesn’t have the votes to be speaker,” Rep. Carlos Gimenez, R-Fla., said after a late Thursday meeting when Jordan sought to hear detractors out and shore
up support.

The holdouts want “nothing” from Jordan, Gimenez said, adding that some of the lawmakers in the meeting simply called on Jordan to drop out of the race.

One extraordinary idea, to give the interim speaker pro tempore, Rep. Patrick McHenry, more powers for the next several months to at least bring the House back
into session and conduct crucial business, was swiftly rejected by Jordan’s own ultra-conservative allies.

A “betrayal,” said Rep. Jim Banks, R-Ind.

Next steps were highly uncertain as angry, frustrated Republicans predict the House could essentially stay closed for the foreseeable future — perhaps until the
mid-November deadline for Congress to approve funding or risk a federal government shutdown.

“We’re trying to figure out if there’s a way we can get back with a Republican-only solution,” said veteran legislator Rep.
</item 14>

<item 15>
Republicans dump Jim Jordan as House Speaker nominee, leaving Congress in crisis yet again (Fortune, 2023-10-20T19:10:22+00:00)
Jordan has been a top Trump ally, particularly during the Jan. 6 Capitol attack by the former president’s backers who were trying to overturn the 2020 election
he lost to Biden. Days later, Trump awarded Jordan a Medal of Freedom.

First elected in 2006, Jordan has few bills to his name from his time in office. He also faces questions about his past.

Some years ago, Jordan denied allegations from former wrestlers during his time as an assistant wrestling coach at Ohio State University who accused him of
knowing about claims they were inappropriately groped by an Ohio State doctor. Jordan has said he was never aware of any abuse.
</item 15>

<item 16>
Will the Panthers fire Frank Reich? Impatient David Tepper could turn up Carolina's hot seat with 'Thursday Night Football' loss (Sporting News,
2023-11-06T21:17:51+00:00)
Instead, he decided to pull the trigger and part with him.

While Reich isn't guaranteed to meet the same fate, it's becoming clearer that he will need to deliver some wins to help earn a second season in charge of the
Panthers.

And as Schefter notes, the team's "Thursday Night Football" game against the Bears may be among the most important games remaining on Carolina's schedule, as
the team grapples with justifying the trade-up to select Young.

Let's keep in mind, [the Panthers] play the Bears Thursday night. The Bears have their No. 1 draft pick. So if the Bears win on Thursday, that's a huge victory
and in a bigger way than just the game itself.

Again, that's not to say that Reich will be fired after Thursday's game. After all, he might not be fired at all if he can help Carolina to earn some wins
during the second half of the season.
</item 16>

<item 17>
Republicans just dumped Jim Jordan again. They're looking for another speaker candidate (Fortune, 2023-10-18T20:36:54+00:00)
Others are simply upset at the way the whole process has dragged out.

They cast their ballots for McCarthy, Majority Leader Steve Scalise — who had been the party’s first nominee to replace McCarthy — and others, one vote even
going to the retired Boehner.

“Jim Jordan will be a great speaker,” Trump had said Tuesday said outside a courthouse in Manhattan, where he is facing business fraud charges. “I think he’s
going to have the votes soon, if not today, over the next day or two.”

Jordan has been a top Trump ally, particularly during the Jan. 6 Capitol attack by the former president’s backers who were trying to overturn the 2020 election
he lost to Biden. Days later, Trump awarded Jordan a Medal of Freedom.

The political climb has been steep for Jordan who is known more as a chaos agent than a skilled legislator, raising questions about how he would lead.
</item 17>

<item 18>
Republicans dump Jim Jordan as House Speaker nominee, leaving Congress in crisis yet again (Fortune, 2023-10-20T19:10:22+00:00)
Republicans dropped Rep. Jim Jordan on Friday as their nominee for House speaker, making the decision during a closed-door session after the hard-edged ally of
Donald Trump failed badly on a third ballot for the gavel.

Afterward, Jordan said simply of his colleagues, “We put the question to them, they made a different decision.”

The hard-charging Judiciary Committee chairman said House Republicans now need to come together and “figure out who our speaker is going to be.”

The House impasse deepening into a full-blown crisis, Republicans have no realistic or workable plan to unite the fractured GOP majority, elect a new speaker
and return to the work of Congress that has been languishing since hard-liners ousted Kevin McCarthy at the start of the month.

Majority Leader Steve Scalise said they’re going “come back and start over” on Monday.

Angry, frustrated Republicans who have been watching their majority control descend into chaos left the private session blaming one another for the divisions
they have created.
</item 18>

<item 19>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
Markov is “a big advocate” for all players being recognised.

“The best thing we can do is wrap our arms around them, and just let him feel what we sort of feel,” he said. “I’ve been on the other side of the fence, and it
is hard because you’re seeing all your friends succeed and sort of living the dream that you aspire to have, but I know it makes people hungrier. I know the
boys who missed out will be the ones who are training the house down, and pushing the boys who have seen the mountain top. They’re going to motivate the boys to
try and see it again.” ‘Incredibly sore’: Howe played out decider with rib injury Peter Ryan

This wasn’t the type of “car crash” injury Jeremy Howe has suffered before, but it was brutal nonetheless. The high-flying Magpie has revealed he played out the
grand final in pain after he was floored by a bone-crunching knock to the ribs from Lions forward Charlie Cameron during the last quarter.
</item 19>

<item 20>
Republicans just dumped Jim Jordan again. They're looking for another speaker candidate (Fortune, 2023-10-18T20:36:54+00:00)
11, 2001, terror attacks to ensure continuity of government.

The novel concept of boosting the interim speaker’s role was gaining favor with a pair of high-profile Republicans: Former GOP speakers Newt Gingrich and John
Boehner.

Gingrich said while he likes Jordan, he has “no faith” the nominee can get much beyond the 200 votes he won in the first vote.

“We can’t sit around and suck our thumbs and hope the world will wait until the House Republicans get their act together,” Gingrich told Fox News’ Sean Hannity
on his show.

Boehner reposted Gingrich’s views saying, “I agree,” on social media.

The two men have deep experience with the subject. Both were chased to early retirement.

“The Republicans are unable to function right now,” Jeffries said late Tuesday. “All options are on the table to end the Republican civil war,” he added
Wednesday.

In nominating Jordan, veteran Republican Rep. Tom Cole of Oklahoma said it was time to end the upheaval that he had warned against with McCarthy’s sudden
ouster.
</item 20>

<item 21>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
With that, he earned him the 2022 NL Manager of the Year Award. However, despite having baseball’s largest budget, the Mets ended their 2023 with a disastrous
75-87. Under the new president of baseball operations David Stearns, the organization is taking a fresh approach. The man who described 2023 as “the roller
coaster of disappointment and hope” presiding over the Mets views his limited options.

Gabe Kapler made the exit three days before the San Francisco Giants season’s conclusion; he could post as a suited candidate. Another likely possibility would
be Craig Counsell, who is nearing the end of his contract with the Milwaukee Brewers. Counsell is the guy to watch out for this summer because of his excellent
relationship with David Stearns. This newest president of baseball operations for the Mets is a former Brewer himself.
</item 21>

<item 22>
Republicans just dumped Jim Jordan again. They're looking for another speaker candidate (Fortune, 2023-10-18T20:36:54+00:00)
No further votes were scheduled.

The holdouts added to a surprisingly large and politically diverse group of 20 Republicans who had rejected Jordan’s nomination the day before, many resenting
the hardball tactics seeking to enforce support, and viewing the Ohio congressman as too extreme for a central seat of U.S. power.

With Republicans in majority control of the House, 221-212, Jordan must pick up most of his GOP foes to win. Wednesday’s tally, with 199 Republicans voting for
Jordan and 212 for Democratic leader Hakeem Jeffries of New York, left no candidate with a clear majority, as the 22 Republicans voted for someone else.

One new Jordan opponent, Rep. Vern Buchanan of Florida, explained his vote, “I think it’s time to move on.”

Bipartisan groups of lawmakers have been floating ways to operate the House by giving greater power to McHenry or another temporary speaker. The House had never
ousted its speaker before McCarthy, and McHenry could tap the temporary powers that were created after the Sept.
</item 22>

<item 23>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
Baker relied on him in the dugout throughout his productive tenure as manager of Houston.

Apart from him, Buck Showalter, former New York Mets manager, Don Mattingly, Toronto Blue Jays bench coach, and A. J. Hinch, Detroit Tigers manager could be
other possibilities.

Next Up Is Cleveland Guardians

Following an 11-year tenure with Cleveland that included leading the team to a 921-757 record (.549), six playoff trips, and the 2016 AL pennant, Terry Francona
announced his resignation. The record made him the winningest manager in franchise history. He had managed the Guardians till the conclusion of the 2023 season,
but now, owing to health concerns, he decides to put his wellbeing first.

Since Cleveland usually has one of the lowest payrolls in baseball, the team’s lineup won’t be receiving a lot of outside reinforcement.
</item 23>

<item 24>
Will the Panthers fire Frank Reich? Impatient David Tepper could turn up Carolina's hot seat with 'Thursday Night Football' loss (Sporting News,
2023-11-06T21:17:51+00:00)
And I don't think that people are thinking that there's trouble right now with those people. But would anybody be surprised with anything that happens in
Carolina this year? No."

"One thing about David Tepper is he's not very patient and he does whatever he wants..



I don't think anybody would be surprised if anything happens in Carolina with the season that they're having" ~ @AdamSchefter #PMSLive
pic.twitter.com/PV7bfVUtHp — Pat McAfee (@PatMcAfeeShow) November 6, 2023

Schefter pointed to Carolina's firing of Rhule as an example of Tepper's impatience. There had been rumors that the owner was going to wait things out with
Rhule in the weeks leading up to his in-season departure. Instead, he decided to pull the trigger and part with him.
</item 24>

<item 25>
MLB free agency tracker: Live updates on news, rumors, signings and trades after 2023 Winter Meetings (Sporting News, 2023-12-23T23:54:00+00:00)
The Pirates also added another left-hander who pitched in 2023 for an AL West team in Marco Gonzales, though he had an offseason stop in Atlanta in the middle.

Bidding for Yamamoto begins Monday

Date: Monday, Dec. 18

Source: Jeff Passan, ESPN

There has been plenty of speculation about offers sent over to Yamamoto to this point, but Passan reports he has yet to receiver any formal offers. However,
that will start to change on Monday, with the bidding slated to begin.

Braves cut Matt Carpenter after trying to trade him

Date: Monday, Dec. 18

Source: Robert Murray, FanSided

Atlanta reportedly was hoping to trade Matt Carpenter after acquiring him in a deal earlier this offseason from the Padres. The team acquired him and took on $4
million along with trading for Ray Kerr, but was looking to deal away his contract to someone else, according to The Athletic's Ken Rosenthal.
</item 25>

<item 26>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
Adams and McStay – who arrived from the Lions in the off-season as an unrestricted free agent – leaned on each other to cope with the difficult moment, and
needed some privacy to deal with their personal misfortune before they could share in the team’s raucous celebrations. McStay may need as many as eight weeks to
recover from the high-grade medial collateral ligament strain he suffered in the club’s preliminary final win. Collingwood’s injured recruit Dan McStay at
training before the grand final. Credit: Eddie Jim “We shed a few tears and a bit of emotion, then we brushed it off and said, ‘Let’s get on with it and go
celebrate with the boys’. It was a great night,” Adams said. John Noble was another sad story, playing every game in the home-and-away season, only to be
dropped for Collingwood’s qualifying final clash with Melbourne and never forcing his way back in.
</item 26>

<item 27>
Republicans just dumped Jim Jordan again. They're looking for another speaker candidate (Fortune, 2023-10-18T20:36:54+00:00)
Once a formality in Congress, the vote for House speaker has devolved into another bitter GOP showdown for the gavel.

As Republicans upset and exhausted by the infighting retreated for private conversations, hundreds of protesters, if not more, amassed outside the Capitol over
the Israel-Hamas war, a stark reminder of the dangers of having the House adrift as political challenges intensify at home and abroad.

Ahead of the morning vote, Jordan, the combative Judiciary Committee chairman, made an unusual plea for party unity — almost daring his colleagues to put
forward the alternative proposal for a temporary speaker.

“We’ve been at this two weeks,” Jordan said at the Capitol. “American people deserve to have their government functioning.”

But as the roll call got under way, he lost more than he gained, picking up three backers but adding more detractors. No further votes were scheduled.
</item 27>

<item 28>
Bryce Harper 'Atta Boy' controversy, explained: Why Orlando Arcia's comments led to backlash, Alanna Rizzo rant (Sporting News, 2023-10-13T21:58:11+00:00)
The only difference was that Janes did not name the player.

The reporting of Arcia's comments proved to be divisive across the baseball community. Among the most prominent to call out Mintz was Rizzo. The "High Heat"
co-host said she was irritated by "bloggers or podcasters" going into the clubhouse and "ruining it for the rest of us" when "some jackoff comes in at the end
of the season that gets a credential, God only knows why." She called the clubhouse "a sacred place" and defended the players who were upset by the reporting of
Arcia's comments, before she called Mintz out by name.

MORE: Every time Nick Castellanos has interrupted a somber moment with a home run

"First of all, this guy, Jake Mintz, that's not even a reporter," Rizzo said. "That's taking away from true reporters and true journalists.
</item 28>

<item 29>
Republicans just dumped Jim Jordan again. They're looking for another speaker candidate (Fortune, 2023-10-18T20:36:54+00:00)
Congress faces daunting challenges, risking a federal shutdown at home if it fails to fund the government and fielding Biden’s requests for aid to help Ukraine
and Israel in the wars abroad.

First elected in 2006, Jordan has few bills to his name from his time in office. He also faces questions about his past. Some years ago, Jordan denied
allegations from former wrestlers during his time as an assistant wrestling coach at Ohio State University who accused him of knowing about claims they were
inappropriately groped by an Ohio doctor. Jordan has said he was never aware of any abuse.

___

Associated Press writers Kevin Freking and Mary Clare Jalonick contributed to this report.
</item 29>

<item 30>
Republicans dump Jim Jordan as House Speaker nominee, leaving Congress in crisis yet again (Fortune, 2023-10-20T19:10:22+00:00)
Next steps are highly uncertain as lawmakers start offering new ideas for a possible speaker. But it appears no one at present can win a GOP majority.

“We’re in a very bad place right now,” McCarthy said earlier.

In a floor vote Friday morning, Jordan’s third reach for the gavel, he lost 25 Republican colleagues, worse than he had fared earlier in the week, and far from
the majority needed, as they reject his hardline approach.

But after two failed votes, Jordan’s third attempt at the gavel essentially collapsed — in large part because more centrist Republicans are revolting over the
nominee and the hardball tactics being used to win their votes. They have been bombarded with harassing phone calls and even reported death threats.

Ahead of the vote, Jordan showed no signs of stepping aside, insisting at a Capitol press conference: “The American people are hungry for change.”

But afterward Jordan told colleagues behind closed doors, “I tried my best,” according to one of his opponents, Rep. Don Bacon, R-Neb.
</item 30>

<item 31>
Hottest seat on each NFC team: Buns burning for these four head coaches (Yardbarker, 2023-11-30T22:29:33+00:00)
— Mike Santa Barbara

NFC South

ATLANTA FALCONS | Quarterback Desmond Ridder: The Falcons have a golden path toward a division crown, but Ridder’s two-interception performance against the
Saints in Week 12 was another reminder Atlanta isn’t a legitimate contender with him. He’ll finish the season leading the Falcons, who will probably get a home
playoff game, but the clock is ticking on Ridder’s time as an NFL starter.

CAROLINA PANTHERS | General manager Scott Fitterer: Owner David Tepper should have the hottest seat, but he isn’t going to fire himself. Instead, when he runs
out of people on the sidelines to fire, he’ll take out his frustration on a GM (partly) responsible for constructing the least impressive roster in football.

NEW ORLEANS SAINTS | Head coach Dennis Allen: New Orleans' 5-6 record against the league’s easiest schedule is bad.
</item 31>

<item 32>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
For example, politics. Days after Clark was ousted, Petersen sent him a message — seen by CNBC — blasting one of his key female executives for wasting her days
at the company on "far left-wing political activism." The executive is a registered Republican. Stephens, the Founders Fund partner, also shared his contempt
for that executive weeks before Clark's departure, a person familiar with the board told CNBC. Stephens did not respond to CNBC's request for comment. Petersen
is also a venture partner at Founders Fund, the firm started by Peter Thiel, who was a prominent supporter of President Trump's 2016 campaign and more recently
bankrolled Senate candidates in Ohio and Arizona. Many of Thiel's closest confidantes at Founders Fund and elsewhere in the venture industry are outspoken
conservatives. Petersen's sole public political contribution in 2023 was to a Democratic political action committee associated with Sen. Joe Manchin of West
Virginia.
</item 32>

<item 33>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Joe Manchin of West Virginia. He doesn't talk much about politics on social media or in interviews. Clark has donated to candidates on both sides of the aisle.
Upon his departure, The Wall Street Journal reported that he was considering running for governor of Texas, but two people familiar with his thinking say it's
not happening anytime soon. Flexport told CNBC that an employee's politics are not relevant in personnel decisions. "Ryan Petersen does not care at all about
anyone's political or personal affiliations. That is their business," the spokesperson said. "It is inappropriate for any employee to spend an excessive amount
of time during work hours on activities unrelated to their role." A person familiar with the female executive said her noncorporate endeavors were largely
related to charitable organizations. Clark has largely remained silent since he was forced to resign on Sept. 5, though in private he's expressed frustration at
how his former team was being treated by Flexport, according to people close to him.
</item 33>

<item 34>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
That said, the skipper market is abuzz!

Starting With The Los Angeles Angels

ADVERTISEMENT Article continues below this ad

After Joe Maddon was relieved of his managerial duties, Phil Nevin signed up as the interim manager for the remaining 106 games of 2022. Post that, he went on
to sign a one-year contract to manage the Angels in 2023, and the interim tag was lifted. Nevin’s 2024 club option was rejected by the Halos, who underwent
partial two seasons of 119-149 (.444) play under his supervision. Since this was a non-negotiable, the seat stands vacant.

The biggest challenge in this scenario is that the Angels star, Shohei Ohtani is yet to reveal which team he would be joining. In case the Angels re-sign the
two-way phenom, the manager would get to head the roster with the 2021 MVP and Mike Trout. A once in a lifetime opportunity.
</item 34>

<item 35>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
Nathan Murphy, who took no further part in the grand final after being concussed in a clash with Brisbane’s Linc McCarthy, spared a thought for all three
players amid the post-match chaos. “It was pretty emotional seeing them. You go from one high like myself to a low like theirs,” Murphy said. “You’ve got to put
yourself in their shoes, and see that, but they’re so good. They’re turning it into a positive, and they’re just happy for everyone else’s success, so it’s
awesome.” The trio’s grand final heartbreak sparked renewed debate about whether every player on the list should receive a premiership medallion, or at least
those who played a certain number of games. First-year Magpie Oleg Markov has experienced both sides of the ledger. He played in Saturday’s premiership, but
missed out on all three Richmond flags (2017, 2019 and 2020) despite playing senior games in each of those years.
</item 35>

<item 36>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Influencer marketing agencies on both ends of the political spectrum are ramping up their recruitment faster than the Federal Elections Commission can regulate
the industry. This year, the conservative agency Influenceable has been recruiting Gen Z creators to rally behind far-right politicians and parrot GOP talking
points, without disclosing their pay. The tactic irked some Republicans, the Texas Tribune reported, including a Texas state representative who called for an
investigation into the company.

Given the resistance to Republican politicians in online spaces that attract young people, it’s unsurprising that candidates may rely on shadowy agencies like
Influenceable to do the work for them. Republican politicians have a reputation for botching even the most straightforward digital campaigns. In May, Florida
Gov. Ron DeSantis launched his presidential campaign on Twitter Spaces in an audio conversation with Elon Musk. The conversation started late and was so riddled
with technical issues that it ended after just 21 minutes. Critics on both the right and the left described the launch as a disaster.
</item 36>

<item 37>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Steinhauser said that a series of interviews and introductions with politicians and media figures at that year’s Conservative Political Action Conference
offered access to a wider conservative audience. The Epoch Times was a “supporting sponsor” for this year’s conference.

“They take advantage of every opportunity,” Steinhauser, who is not currently working for The Epoch Times, continued. “They studied digital marketing. They
learned how to work the system. And they did it. They're smarter than people give them credit for, and they’ve got the money to back it up.”

As a nonprofit, The Epoch Times is exempt from most federal taxes. Its mission, according to tax filings, is independent journalism, “outside of political
interests and the pursuit of profit, for the public benefit and to be truly responsible to society.”

Neither the chairman nor the editor-in-chief of The Epoch Times returned multiple requests for comment. Representatives for The Epoch Times have previously
defended it against critical reporting, labeling reports of the paper’s conservative mission, and its penchant for misinformation, “smears.”
</item 37>

<item 38>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
A once in a lifetime opportunity. On the flip side, if they lose Ohtani, the roster would need a solid revamp. Not to mention the Angles are infamous for their
below-par farm system and playoff drought spanning 9 seasons.

With that out in the open, what are the possible options for the Halos? Ray Montgomery could be an option, considering that he began his tenure with the Angels.
Walt Weiss could potentially be a decent fit, too. Weiss has been a part of a successful team in the Atlanta Braves recently, having been their bench coach
since before the 2018 season. Additionally, among other options are Ron Washington and Clayton McCullough. Though these options are open, no solid information
has been revealed yet as to who would fill up the position.

Moving On To The Houston Astros

After his fourth season with the Astros and his 26th big league managerial season, Dusty Baker announced his retirement last week.
</item 38>

<item 39>
Top 25 MLB offseason trade candidates (Yardbarker, 2023-11-13T23:16:32+00:00)
New York has subsequently walked back some of their statements about a possible retool. They’re still aiming to compete in ’24 even if they’re signaling they
won’t blow away the top of the free agent market.

First-year president of baseball operations David Stearns has twice publicly said he anticipates Alonso being the Opening Day first baseman in Queens. That
won’t stop teams from trying, but an offseason deal looks decidedly unlikely.

Others of note

A’s: Seth Brown

Braves: Vaughn Grissom

Brewers: Adrian Houser, Devin Williams, Brandon Woodruff

Cardinals: Alec Burleson, Tommy Edman, Nolan Gorman, Tyler O’Neill

Giants: J.D.
</item 39>

<item 40>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
An attendee asked Petersen whether Flexport would ever get into last-mile logistics. Petersen paused, glanced at his watch, and said to keep an eye on the
morning news, according to a Flexport employee who witnessed the exchange and by a person who was told independently. The comment alarmed Clark and Flexport
executives, who were concerned that Petersen had disclosed material nonpublic information about a publicly traded company, according to people familiar with the
matter. Petersen didn't respond to calls or messages from CNBC, and the company declined to make him available for an interview. A Flexport spokesperson didn't
respond to CNBC's question about whether Petersen was aware of concerns about his statement at the event.

The 'whistleblower'

Clark's first quarterly board meeting as sole CEO was June 1. His second was Aug. 31, days before he was forced out. The board was made up largely of investors
who were betting on the founder.
</item 40>

<item 41>
McRae reveals hidden message he carried under collar of his grand final shirt (The Sydney Morning Herald, 2023-09-30T22:45:39+00:00)
“I’m super grateful that I’ve got a little chant like that, and hopefully, it’s a little legacy I can continue, and I’m just happy the Magpie army are looking
after me. I feel like they’re always on my side, no matter what mistake I make ... if anything, they motivate me to continue to take the game on and just be my
true self.” Markov felt like he was cheating on Collingwood when he began training with the Blues, after finding out the Pies overlooked him for what was then
their final list spot.

That followed Gold Coast delisting the 27-year-old, who also played 23 games for Richmond. There was interest in him at the time, but he feared his career might
be over. “I went through the national draft and no one looked into me, so there were technically 17 clubs that didn’t really want me,” he said.
</item 41>

<item 42>
N.F.L. Executives on the Biggest Questions Facing Super Bowl Contenders (The New York Times, 2023-10-16T23:58:53+00:00)
Randy Mueller raised the thought last week, recalling examples from his career as a GM when offering a pick one round higher than a prospect’s actual draft
round proved alluring. Detroit used a third-round choice for Hooker, who is recovering from ACL surgery. Hooker would have been valued higher if healthy. Could
that be true again at some point in the future?

• News that Indianapolis Colts rookie quarterback Anthony Richardson might undergo season-ending shoulder surgery could carry a silver lining. Richardson got to
play enough for the Colts to evaluate where he stands, but if he shuts it down for the season, neither he nor the team would have to suffer through a full
season of growing pains. Gardner Minshew’s three-pick game against Jacksonville on Sunday works against the idea Indy is better positioned to compete with the
journeyman in the lineup, but most coaches and execs I’ve spoken with believe that to be the case in the short term.
</item 42>

<item 43>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Her “Among Us” stream, which featured creators like Pokimane, Hasan Piker, Corpse Husband, Mxmtoon and other Twitch celebrities, was one of the most viewed
streams in the site’s history. Ocasio-Cortez has hosted multiple wildly successful streams since, from charity fundraising streams to discussing labor issues
with viewers.

Rep. Matt Gaetz (R-FL) famously struggled with his own Twitch debut. Last year, he launched his channel with a 30-minute diatribe about the January. 6 Capitol
riot, featuring former Trump speechwriter Darren Beattie. The stream peaked at just six live viewers. He left his chat room open when he finally went offline,
which allowed Twitch users to bombard his channel with ASCII dicks. Between walls of lewd — but incredibly creative — text art, users bashed Gaetz and
encouraged other viewers to read about the allegations of sex trafficking against him. (The Justice Department ultimately concluded its investigation without
charging Gaetz.)
</item 43>

<item 44>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In a blog post ahead of today’s hearing — which deploys a crisis-PR-esque headline claim of “setting the record straight” — she criticized the article as “a
series of insinuations looking for a home”; claiming it paired an outline of “a selection of meetings I had, of events I attended, or conferences I addressed”
with “a conspiratorial tone” in an attempt “to create the impression of financial influence where there is none”.

Fotiadis was asked by the LIBE committee about the accusation that the journalists had, essentially, been spreading disinformation — and specifically whether he
believed Johansson and the Commission’s response to it amounted to a restriction on media freedom. He responded by saying he did not think that was the case.
But went on to express surprise at how the Commission had reacted to the scrutiny — to its instinct to deploy “spin-doctor” tactics to try to discredit the
article, rather than engaging with the substance of the concerns being raised.
</item 44>

<item 45>
ASX set to open higher as Wall Street rebounds; $A rises (The Age, 2023-10-04T21:01:01+00:00)
Wall Street is also absorbing the ouster of Kevin McCarthy as the speaker of the House of Representatives. The unprecedented move to remove a speaker from the
position likely doesn’t change much in the short term, with funding for the US government set until November 17.

“That said, a leadership vacuum in the House raises the odds of a government shutdown when the current funding extension expires,” according to economists at
Goldman Sachs. A shutdown would drag on the US economy, raising the risk of a recession, though financial markets have held up relatively well through past
shutdowns. On Wall Street, big tech stocks helped to support the market after leading it lower a day earlier. They tend to move more sharply with expectations
for rates because high-growth stocks are seen as some of the biggest victims of high yields. In markets abroad, stock indexes were mixed across much of Europe.
</item 45>

<item 46>
Republicans dump Jim Jordan as House Speaker nominee, leaving Congress in crisis yet again (Fortune, 2023-10-20T19:10:22+00:00)
A closed-door meeting Thursday to regroup grew heated at times with Republican factions blaming one another for sending their majority into chaos, lawmakers
said.

Elevating McHenry to an expanded speaker’s role could be a possible off-ramp for the crisis, but it would not be as politically simple as it might seem.

Republicans are loath to partner with the Democrats in a bipartisan way on the arrangement, and it’s highly unlikely Republicans could agree to give McHenry
more powers on their own, since their hard-liners don’t like it.

McHenry himself has brushed off attempts to take the job more permanently after he was appointed to the role after the unprecedented ouster of McCarthy more
than two weeks ago.

To win over GOP colleagues, Jordan had relied on backing from Trump, the party’s front-runner in the 2024 election, and groups pressuring rank-and-file
lawmakers for the vote. But they were not enough and in fact backfired on some.

Jordan has been a top Trump ally, particularly during the Jan.
</item 46>

<item 47>
Will the Panthers fire Frank Reich? Impatient David Tepper could turn up Carolina's hot seat with 'Thursday Night Football' loss (Sporting News,
2023-11-06T21:17:51+00:00)
The Panthers entered the 2023 NFL season shrouded in optimism. The team had moved on from Matt Rhule, who proved to be an ineffective NFL coach, and added a
potential franchise quarterback to the fold in Bryce Young.

The hope was that those moves would turn Carolina into a contender in the wide-open NFC South.

Instead, they find themselves not only at the bottom of the division but also sporting one of the worst records in the NFL at 1-7.

Young hasn't yet looked comfortable in the Panthers' offense, and he is coming off one of his worst games as a starter against the Colts. He threw three
interceptions in that contest, including two pick-sixes to Kenny Moore in a 27-13 defeat.

MORE: Full list of rookie quarterbacks to start an NFL game in 2023

The rest of the Panthers' offense hasn't been much better.
</item 47>

<item 48>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
This newest president of baseball operations for the Mets is a former Brewer himself.

The Fifth Team In The List Is San Diego Padres

Bob Melvin was said to be returning to the Padres as manager, despite the team’s 82-80 record and 2023 postseason absence. But in a turn of events, the San
Francisco Giants hired Melvin when San Diego gave permission to interview him for SanFran’s managerial vacancy.

ADVERTISEMENT Article continues below this ad

Now, the Padres’ vacant position is linking to former Cardinals manager Mike Shildt multiple times. Bob Nightengale of USA Today Sports reports that Shildt is
the front-runner to take over. “The Padres will be hiring their sixth manager in just 10 years under (general manager) A. J. Preller. Former St. Louis Cardinals
manager Mike Shildt is the favorite while associate manager Ryan Flaherty is getting strong consideration,” Nightengale said.
</item 48>

<item 49>
Will the Panthers fire Frank Reich? Impatient David Tepper could turn up Carolina's hot seat with 'Thursday Night Football' loss (Sporting News,
2023-11-06T21:17:51+00:00)
The Panthers aren't guaranteed to fire Reich even amid their poor season. But as ESPN's Adam Schefter implied on "The Pat McAfee Show," the retread coach's seat
is growing hotter with each passing week.

"I don't think anybody's got a long rope there just because of the type of season that they're having," Schefter said when asked about Reich's status in
Carolina.

Schefter stopped short of saying that Reich was on the hot seat. However, he detailed that owner David Tepper wouldn't be afraid to move on from Reich if he
deemed it necessary for the success of his team.

"One thing about David Tepper: he's not very patient," Schefter said. "He's as successful as he is because of the way he's operated his business. And it's
worked for him, basically at every level. He does what he wants. And I don't think that people are thinking that there's trouble right now with those people.
</item 49>

<item 50>
Amidst Managerial Shake-Ups, These 5 MLB Teams Are Looking for a New Leader: Who Are the Top Candidates? (Essentially Sports, 2023-10-30T22:30:39+00:00)
2023 has been a topsy-turvy year for many teams. While some have outshone others, these 5 teams are at a crossroads, with a common stifling problem. Amid the
heavy restructuring that many of the MLB teams have seen of late, there are pentagonal vacancies for managers. The New York Mets, the Los Angeles Angels, the
Houston Astros, the Cleveland Guardians, and the San Diego Padres are in dire need of filling up the managerial position as the year ends.

America’s Favorite Video Today

While some team representatives skim through names within the MLB world, some hope to look for an outside hire. It could be a risky state for all of them.
Nevertheless, there are many possibilities and roadblocks one might encounter. Be it budgetary issues, past performance, or availability of candidates, these
teams have not had success in putting a pin on one candidate. That said, the skipper market is abuzz!
</item 50>
=== END ITEM id=d361d6f6893d26df ===
