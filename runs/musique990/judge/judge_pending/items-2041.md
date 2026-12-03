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

This file has 3 items.

=== ITEM id=8dfe0f2fb134dc1d ===
Gold sentences and facts:
Sentence 0: The first debate was held on September 30 at the University of Miami, moderated by Jim Lehrer of PBS. During the debate, slated to focus on foreign policy, Kerry accused Bush of having failed to gain international support for the 2003 Invasion of Iraq, saying the only countries assisting the U.S. during the invasion were the United Kingdom and Australia. Bush replied to this by saying, "Well, actually, he forgot Poland." Later, a consensus formed among mainstream pollsters and pundits that Kerry won the debate decisively, strengthening what had come to be seen as a weak and troubled campaign. In the days after, coverage focused on Bush's apparent annoyance with Kerry and numerous scowls and negative facial expressions.
  Fact 0.0: The first debate was held on September 30 at the University of Miami.
  Fact 0.1: The first debate was moderated by Jim Lehrer of PBS.
  Fact 0.2: The debate was slated to focus on foreign policy.
  Fact 0.3: During the debate, Kerry accused Bush of having failed to gain international support for the 2003 Invasion of Iraq.
  Fact 0.4: Kerry said the only countries assisting the U.S. during the invasion were the United Kingdom and Australia.
  Fact 0.5: Bush replied by saying, 'Well, actually, he forgot Poland.'
  Fact 0.6: A consensus formed among mainstream pollsters and pundits that Kerry won the debate decisively.
  Fact 0.7: Kerry's debate win strengthened what had come to be seen as a weak and troubled campaign.
  Fact 0.8: In the days after the debate, coverage focused on Bush's apparent annoyance with Kerry.
  Fact 0.9: In the days after the debate, coverage focused on numerous scowls and negative facial expressions by Bush.
Sentence 1: University of Miami Latin: Universitas Miamiensis Motto Magna est veritas (Latin) Motto in English Great is the truth Type Private Established 1925; 93 years ago (1925) Academic affiliations NAICU SURA ORAU Endowment $949 million (2017) Budget $3.3 billion (2016) Chairman Richard D. Fain President Julio Frenk Provost Jeffrey Duerk Academic staff 3,045 Administrative staff 10,985 Students 16,801 Undergraduates 10,849 Postgraduates 5,952 Location Coral Gables, Florida, U.S. Campus Suburban Total 453 acres (1.83 km) Colors Orange, Green, White Nickname Hurricanes Sporting affiliations NCAA Division I -- ACC Mascot Sebastian the Ibis Website www.miami.edu
  Fact 1.0: The University of Miami was established in 1925.
  Fact 1.1: The University of Miami is a private institution.
  Fact 1.2: The University of Miami's motto is Magna est veritas (Latin), meaning Great is the truth.
  Fact 1.3: The University of Miami's endowment is $949 million (2017).
  Fact 1.4: The University of Miami's budget is $3.3 billion (2016).
  Fact 1.5: The University of Miami's chairman is Richard D. Fain.
  Fact 1.6: The University of Miami's president is Julio Frenk.
  Fact 1.7: The University of Miami's provost is Jeffrey Duerk.
  Fact 1.8: The University of Miami has 3,045 academic staff.
  Fact 1.9: The University of Miami has 10,985 administrative staff.
  Fact 1.10: The University of Miami has 16,801 students.
  Fact 1.11: The University of Miami has 10,849 undergraduates.
  Fact 1.12: The University of Miami has 5,952 postgraduates.
  Fact 1.13: The University of Miami is located in Coral Gables, Florida, U.S.
  Fact 1.14: The University of Miami has a suburban campus totaling 453 acres (1.83 km).
  Fact 1.15: The University of Miami's colors are orange, green, and white.
  Fact 1.16: The University of Miami's nickname is Hurricanes.
  Fact 1.17: The University of Miami's academic affiliations include NAICU, SURA, and ORAU.
  Fact 1.18: The University of Miami competes in NCAA Division I in the ACC.
  Fact 1.19: The University of Miami's mascot is Sebastian the Ibis.
  Fact 1.20: The University of Miami's website is www.miami.edu.

Retrieved items:
<item 1>
2004 United States presidential election
The first debate was held on September 30 at the University of Miami, moderated by Jim Lehrer of PBS. During the debate, slated to focus on foreign policy,
Kerry accused Bush of having failed to gain international support for the 2003 Invasion of Iraq, saying the only countries assisting the U.S. during the
invasion were the United Kingdom and Australia. Bush replied to this by saying, "Well, actually, he forgot Poland." Later, a consensus formed among mainstream
pollsters and pundits that Kerry won the debate decisively, strengthening what had come to be seen as a weak and troubled campaign. In the days after, coverage
focused on Bush's apparent annoyance with Kerry and numerous scowls and negative facial expressions.
</item 1>

<item 2>
1824 United States presidential election
The United States presidential election of 1824 was the tenth quadrennial presidential election, held from Tuesday, October 26, to Thursday, December 2, 1824.
John Quincy Adams was elected President on February 9, 1825. The election was the only one in history to be decided by the House of Representatives under the
provisions of the Twelfth Amendment to the United States Constitution after no candidate secured a majority of the electoral vote. It was also the first U.S.
presidential election where the popular vote was recorded, and the only presidential election in which the candidate who received a plurality of electoral votes
(Andrew Jackson) did not become President, a source of great bitterness for Jackson and his supporters, who proclaimed the election of Adams a corrupt bargain.
</item 2>

<item 3>
Astrodome
On Opening Day, April 9, 1965, a sold - out crowd of 47,879 watched an exhibition game between the Houston Astros and the New York Yankees. President Lyndon B.
Johnson and his wife Lady Bird were in attendance, as well as Texas Governor John Connally and Houston Mayor Louie Welch. Governor Connally tossed out the first
ball for the first game ever played indoors. Dick ``Turk ''Farrell of the Astros threw the first pitch. Mickey Mantle had both the first hit (a single) and the
first home run in the Astrodome. The Astros beat the Yankees that night, 2 - 1.
</item 3>

<item 4>
2004 United States presidential election
The morning after the election, the major candidates were neck and neck. It was clear that the result in Ohio, along with two other states who had still not
declared (New Mexico and Iowa), would decide the winner. Bush had established a lead of around 130,000 votes but the Democrats pointed to provisional ballots
that had yet to be counted, initially reported to number as high as 200,000. Bush had preliminary leads of less than 5% of the vote in only four states, but if
Iowa, Nevada and New Mexico had all eventually gone to Kerry, a win for Bush in Ohio would have created a 269–269 tie in the Electoral College. The result of an
electoral tie would cause the election to be decided in the House of Representatives with each state casting one vote, regardless of population. Such a scenario
would almost certainly have resulted in a victory for Bush, as Republicans controlled more House delegations. Therefore, the outcome of the election hinged
solely on the result in Ohio, regardless of the final totals elsewhere.
</item 4>

<item 5>
Battle of Bunker Hill
400 3,000 + Casualties and losses 115 killed, 305 wounded, 30 captured (20 POWs died) Total: 450 19 officers killed 62 officers wounded 207 soldiers killed 766
soldiers wounded Total: 1,054
</item 5>

<item 6>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 6>

<item 7>
John Kerry
After returning to the United States, Kerry joined the Vietnam Veterans Against the War (VVAW). Then numbering about 20,000, VVAW was considered by some
(including the administration of President Richard Nixon) to be an effective, if controversial, component of the antiwar movement. Kerry participated in the
"Winter Soldier Investigation" conducted by VVAW of U.S. atrocities in Vietnam, and he appears in a film by that name that documents the investigation.
According to Nixon Secretary of Defense Melvin Laird, "I didn't approve of what he did, but I understood the protesters quite well", and he declined two
requests from the Navy to court martial Reserve Lieutenant Kerry over his antiwar activity.
</item 7>

<item 8>
John Kerry
Kerry established a separate political action committee, Keeping America's Promise, which declared as its mandate "A Democratic Congress will restore
accountability to Washington and help change a disastrous course in Iraq", and raised money and channeled contributions to Democratic candidates in state and
federal races. Through Keeping America's Promise in 2005, Kerry raised over $5.5 million for other Democrats up and down the ballot. Through his campaign
account and his political action committee, the Kerry campaign operation generated more than $10 million for various party committees and 179 candidates for the
U.S. House, Senate, state and local offices in 42 states focusing on the midterm elections during the 2006 election cycle. "Cumulatively, John Kerry has done as
much if not more than any other individual senator", Hassan Nemazee, the national finance chairman of the DSCC said.
</item 8>

<item 9>
2004 United States presidential election
Bush and Kerry met for the third and final debate at Arizona State University on October 13. 51 million viewers watched the debate which was moderated by Bob
Schieffer of CBS News. However, at the time of the ASU debate, there were 15.2 million viewers tuned in to watch the Major League Baseball playoffs broadcast
simultaneously. After Kerry, responding to a question about gay rights, reminded the audience that Vice President Cheney's daughter was a lesbian, Cheney
responded with a statement calling himself "a pretty angry father" due to Kerry using Cheney's daughter's sexual orientation for his political purposes.
</item 9>

<item 10>
John Kerry
In 1996, Kerry faced a difficult re-election fight against Governor William Weld, a popular Republican incumbent who had been re-elected in 1994 with 71% of the
vote. The race was covered nationwide as one of the most closely watched Senate races that year. Kerry and Weld held several debates and negotiated a campaign
spending cap of $6.9 million at Kerry's Beacon Hill townhouse. Both candidates spent more than the cap, with each camp accusing the other of being first to
break the agreement. During the campaign, Kerry spoke briefly at the 1996 Democratic National Convention. Kerry won re-election with 53 percent to Weld's 45
percent.
</item 10>

<item 11>
Yale University
Between 1892, when Harvard and Yale met in one of the first intercollegiate debates, and 1909, the year of the first Triangular Debate of Harvard, Yale, and
Princeton, the rhetoric, symbolism, and metaphors used in athletics were used to frame these early debates. Debates were covered on front pages of college
newspapers and emphasized in yearbooks, and team members even received the equivalent of athletic letters for their jackets. There even were rallies sending off
the debating teams to matches. Yet, the debates never attained the broad appeal that athletics enjoyed. One reason may be that debates do not have a clear
winner, as is the case in sports, and that scoring is subjective. In addition, with late 19th-century concerns about the impact of modern life on the human
body, athletics offered hope that neither the individual nor the society was coming apart.
</item 11>

<item 12>
Battle of Suwon Airfield
The Battle of Suwon Airfield was the first aerial battle of the Korean War occurring on June 27, 1950 over Kimpo Airfield and Suwon Airfield. The battle,
between aircraft of the United States and North Korea, ended in a victory for the US Air Force after nine of its aircraft successfully shot down seven North
Korean People's Air Force aircraft. It was the first direct engagement of the Air Battle of South Korea.
</item 12>

<item 13>
John Kerry
During his tour on the guided missile frigate USS Gridley, Kerry requested duty in South Vietnam, listing as his first preference a position as the commander of
a Fast Patrol Craft (PCF), also known as a "Swift boat." These 50-foot (15 m) boats have aluminum hulls and have little or no armor, but are heavily armed and
rely on speed. "I didn't really want to get involved in the war", Kerry said in a book of Vietnam reminiscences published in 1986. "When I signed up for the
swift boats, they had very little to do with the war. They were engaged in coastal patrolling and that's what I thought I was going to be doing." However, his
second choice of billet was on a river patrol boat, or "PBR", which at the time was serving a more dangerous duty on the rivers of Vietnam.
</item 13>

<item 14>
2004 United States presidential election
The following week, John Edwards won the South Carolina primary and finished a strong second in Oklahoma to Clark. Lieberman dropped out of the campaign the
following day. Kerry dominated throughout February and his support quickly snowballed as he won caucuses and primaries, taking in a string of wins in Michigan,
Washington, Maine, Tennessee, Washington, D.C., Nevada, Wisconsin, Utah, Hawaii, and Idaho. Clark and Dean dropped out during this time, leaving Edwards as the
only real threat to Kerry. Kucinich and Sharpton continued to run despite poor results at the polls.
</item 14>

<item 15>
2000 United States presidential election
The United States presidential election of 2000 was the 54th quadrennial presidential election. It was held on Tuesday, November 7, 2000. Republican candidate
George W. Bush, the Governor of Texas and the eldest son of the 41st President George H.W. Bush, narrowly defeated Democratic nominee Al Gore, the incumbent
vice president. It was the fourth of five presidential elections in which the winning candidate lost the popular vote.
</item 15>

<item 16>
John Kerry
In his 2004 presidential campaign, Kerry criticized George W. Bush for the Iraq War. He and his running mate, North Carolina Senator John Edwards, lost the
election, finishing 35 electoral votes behind Bush and Vice President Dick Cheney. Kerry returned to the Senate, becoming Chairman of the Senate Committee on
Small Business and Entrepreneurship in 2007 and then of the Foreign Relations Committee in 2009. In January 2013, Kerry was nominated by President Barack Obama
to succeed outgoing Secretary of State Hillary Clinton and then confirmed by the U.S. Senate, assuming the office on February 1, 2013.
</item 16>

<item 17>
The Green (Dartmouth College)
The Green (formally the College Green) is a grass-covered field and common space at the center of Dartmouth College, an Ivy League university located in
Hanover, New Hampshire, United States. It was among the first parcels of land obtained by the College upon its founding in 1769, and is the only creation of the
18th century remaining at the center of the campus. After being cleared of pine trees, it initially served as a pasture and later as an athletic field for
College sporting events. Today, it is a central location for rallies, celebrations, and demonstrations, and serves as a general, all-purpose recreation area.
The College describes the Green as "historic" and as the "emotional center" of the institution.
</item 17>

<item 18>
2004 United States presidential election
Bush's margin of victory in the popular vote was the smallest ever for a reelected incumbent president, but marked the first time since his father's victory 16
years prior that a candidate won a majority of the popular vote. The electoral map closely resembled that of 2000, with only three states changing sides: New
Mexico and Iowa voted Republican in 2004 after having voted Democratic in 2000, while New Hampshire voted Democratic in 2004 after previously voting Republican.
In the Electoral College, Bush received 286 votes to Kerry's 252.
</item 18>

<item 19>
Clay Center, Kansas
As of the census of 2000, there were 4,564 people, 1,979 households, and 1,258 families residing in the city. The population density was 1,762.4 people per
square mile (680.4/km²). There were 2,191 housing units at an average density of 846.0 per square mile (326.6/km²). The racial makeup of the city was 97.98%
White, 0.64% African American, 0.33% Native American, 0.20% Asian, 0.07% from other races, and 0.79% from two or more races. Hispanic or Latino of any race were
0.53% of the population.
</item 19>

<item 20>
John Kerry
During his bid to be elected president in 2004, Kerry frequently criticized President George W. Bush for the Iraq War. While Kerry had initially voted in
support of authorizing President Bush to use force in dealing with Saddam Hussein, he voted against an $87 billion supplemental appropriations bill to pay for
the subsequent war. His statement on March 16, 2004, "I actually did vote for the $87 billion before I voted against it," helped the Bush campaign to paint him
as a flip-flopper and has been cited as contributing to Kerry's defeat.
</item 20>

<item 21>
John Kerry
Kerry was born in Aurora, Colorado and attended boarding school in Massachusetts and New Hampshire. He graduated from Yale University class of 1966 with a
political science major. Kerry enlisted in the Naval Reserve in 1966, and during 1968–1969 served an abbreviated four-month tour of duty in South Vietnam as
officer-in-charge (OIC) of a Swift Boat. For that service, he was awarded combat medals that include the Silver Star Medal, Bronze Star Medal, and three Purple
Heart Medals. Securing an early return to the United States, Kerry joined the Vietnam Veterans Against the War organization in which he served as a nationally
recognized spokesman and as an outspoken opponent of the Vietnam War. He appeared in the Fulbright Hearings before the Senate Committee on Foreign Affairs where
he deemed United States war policy in Vietnam to be the cause of war crimes.
</item 21>

<item 22>
John Kerry
Kerry chaired the Senate Select Committee on POW/MIA Affairs from 1991 to 1993. The committee's report, which Kerry endorsed, stated there was "no compelling
evidence that proves that any American remains alive in captivity in Southeast Asia." In 1994 the Senate passed a resolution, sponsored by Kerry and fellow
Vietnam veteran John McCain, that called for an end to the existing trade embargo against Vietnam; it was intended to pave the way for normalization. In 1995,
President Bill Clinton normalized diplomatic relations with the country of Vietnam.
</item 22>

<item 23>
2004 United States presidential election
On July 6, John Kerry selected John Edwards as his running mate, shortly before the 2004 Democratic National Convention in Boston, held later that month. Days
before Kerry announced Edwards as his running mate, Kerry gave a short list of three candidates: Sen John Edwards, Rep Dick Gephardt, and Gov Tom Vilsack.
Heading into the convention, the Kerry/Edwards ticket unveiled their new slogan—a promise to make America "stronger at home and more respected in the world."
Kerry made his Vietnam War experience the prominent theme of the convention. In accepting the nomination, he began his speech with, "I'm John Kerry and I'm
reporting for duty." He later delivered what may have been the speech's most memorable line when he said, "the future doesn't belong to fear, it belongs to
freedom", a quote that later appeared in a Kerry/Edwards television advertisement.
</item 23>

<item 24>
1920 United States presidential election
Socialist Party candidate Eugene V. Debs received 913,664 popular votes (3.4 percent), despite the fact that he was in prison at the time for advocating
non-compliance with the draft during World War I. This was the largest number of popular votes ever received by a Socialist Party candidate in the United
States, although not the largest percentage of the popular vote. Debs received double this percentage in the election of 1912. The 1920 election was Debs' fifth
and last attempt to become president.
</item 24>

<item 25>
John Kerry
In the State Department, Kerry quickly earned a reputation "for being aloof, keeping to himself, and not bothering to read staff memos." Career State Department
officials have complained that power has become too centralized under Kerry's leadership, which slows department operations when Kerry is on one of his frequent
overseas trips. Others in State describe Kerry as having "a kind of diplomatic attention deficit disorder" as he shifts from topic to topic instead of focusing
on long-term strategy. When asked whether he was traveling too much, he responded, "Hell no. I'm not slowing down." Despite Kerry's early achievements, morale
at State is lower than under Hillary Clinton according to department employees. However, after Kerry's first six months in the State Department, a Gallup poll
found he had high approval ratings among Americans as Secretary of State. After a year, another poll showed Kerry's favorability continued to rise. Less than
two years into Kerry's term, the Foreign Policy Magazine's 2014 Ivory Tower survey of international relations scholars asked, "Who was the most effective U.S.
Secretary of State in the past 50 years?"; John Kerry and Lawrence Eagleburger tied for 11th place out of the 15 confirmed Secretaries of State in that period.
</item 25>

<item 26>
Captain Mike Across America
Captain Mike Across America is a film written, directed and narrated by Michael Moore. It was filmed prior to the 2004 election, when the polling margin between
candidates George W. Bush and John Kerry could have tipped either way. It debuted at the Toronto International Film Festival on September 7 and 8, 2007. The
film was re-edited by Moore into "Slacker Uprising", which was released for free on the Internet on September 23, 2008.
</item 26>

<item 27>
Alaska
Alaska regularly supports Republicans in presidential elections and has done so since statehood. Republicans have won the state's electoral college votes in all
but one election that it has participated in (1964). No state has voted for a Democratic presidential candidate fewer times. Alaska was carried by Democratic
nominee Lyndon B. Johnson during his landslide election in 1964, while the 1960 and 1968 elections were close. Since 1972, however, Republicans have carried the
state by large margins. In 2008, Republican John McCain defeated Democrat Barack Obama in Alaska, 59.49% to 37.83%. McCain's running mate was Sarah Palin, the
state's governor and the first Alaskan on a major party ticket. Obama lost Alaska again in 2012, but he captured 40% of the state's vote in that election,
making him the first Democrat to do so since 1968.
</item 27>

<item 28>
John Kerry
Kerry told Christianity Today in October 2004 "I'm a Catholic and I practice, but at the same time I have an open-mindedness to many other expressions of
spirituality that come through different religions... I've spent some time reading and thinking about religion and trying to study it, and I've arrived at not
so much a sense of the differences, but a sense of the similarities in so many ways." He said that he believed that the Torah, the Qur'an, and the Bible all
share a fundamental story which connects with readers.
</item 28>

<item 29>
John Kerry
In the 2004 Democratic presidential primaries, John Kerry defeated several Democratic rivals, including Sen. John Edwards (D-North Carolina.), former Vermont
Governor Howard Dean and retired Army General Wesley Clark. His victory in the Iowa caucuses is widely believed to be the tipping point where Kerry revived his
sagging campaign in New Hampshire and the February 3, 2004, primary states like Arizona, South Carolina and New Mexico. Kerry then went on to win landslide
victories in Nevada and Wisconsin. Kerry thus won the Democratic nomination to run for President of the United States against incumbent George W. Bush. On July
6, 2004, he announced his selection of John Edwards as his running mate. Democratic strategist Bob Shrum, who was Kerry's 2004 campaign adviser, wrote an
article in Time magazine claiming that after the election, Kerry had said that he wished he'd never picked Edwards, and that the two have since stopped speaking
to each other. In a subsequent appearance on ABC's This Week, Kerry refused to respond to Shrum's allegation, calling it a "ridiculous waste of time."
</item 29>

<item 30>
2004 United States presidential election
In the afternoon Ohio's Secretary of State, Ken Blackwell, announced that it was statistically impossible for the Democrats to make up enough valid votes in the
provisional ballots to win. At the time provisional ballots were reported as numbering 140,000 (and later estimated to be only 135,000). Faced with this
announcement, John Kerry conceded defeat. Had Kerry won Ohio, he would have won the election despite losing the national popular vote by over 3 million votes, a
complete reversal of the 2000 election when Bush won the presidency despite losing the popular vote to Al Gore by over 500,000 votes.
</item 30>

<item 31>
Battle of Bunker Hill
The battle was a tactical, though somewhat Pyrrhic victory for the British, as it proved to be a sobering experience for them, involving many more casualties
than the Americans had incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular
army troops in battle. Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties
were comparatively much fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 31>

<item 32>
1968 United States presidential election
Incumbent Democratic President Lyndon B. Johnson had been the early front - runner for his party's nomination, but he announced his withdrawal from the race
after anti-Vietnam War candidate Eugene McCarthy finished second in the New Hampshire primary. McCarthy, former Attorney General Robert F. Kennedy, and Vice
President Humphrey emerged as the three major candidates in the Democratic primaries until Kennedy was assassinated in June 1968. Humphrey won the presidential
nomination at the 1968 Democratic National Convention, which saw numerous anti-war protests. Nixon entered the 1968 Republican primaries as the front - runner,
and he defeated Nelson Rockefeller, Ronald Reagan, and other candidates at the 1968 Republican National Convention to win his party's nomination. Governor
George Wallace of Alabama ran on the American Independent Party ticket, campaigning in favor of racial segregation.
</item 32>

<item 33>
Dwight D. Eisenhower
Two controversies during the campaign tested him and his staff, but did not affect the campaign. One involved a report that Nixon had improperly received funds
from a secret trust. Nixon spoke out adroitly to avoid potential damage, but the matter permanently alienated the two candidates. The second issue centered on
Eisenhower's relented decision to confront the controversial methods of Joseph McCarthy on his home turf in a Wisconsin appearance. Just two weeks prior to the
election, Eisenhower vowed to go to Korea and end the war there. He promised to maintain a strong commitment against Communism while avoiding the topic of NATO;
finally, he stressed a corruption-free, frugal administration at home.
</item 33>

<item 34>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 34>

<item 35>
Military history of the United States
The Persian Gulf War was a conflict between Iraq and a coalition force of 34 nations led by the United States. The lead up to the war began with the Iraqi
invasion of Kuwait in August 1990 which was met with immediate economic sanctions by the United Nations against Iraq. The coalition commenced hostilities in
January 1991, resulting in a decisive victory for the U.S. led coalition forces, which drove Iraqi forces out of Kuwait with minimal coalition deaths. Despite
the low death toll, over 180,000 US veterans would later be classified as "permanently disabled" according to the US Department of Veterans Affairs (see Gulf
War Syndrome). The main battles were aerial and ground combat within Iraq, Kuwait and bordering areas of Saudi Arabia. Land combat did not expand outside of the
immediate Iraq/Kuwait/Saudi border region, although the coalition bombed cities and strategic targets across Iraq, and Iraq fired missiles on Israeli and Saudi
cities.
</item 35>

<item 36>
CNN/YouTube presidential debates
The CNN/YouTube presidential debates were a series of televised debates in which United States presidential hopefuls field questions submitted through the video
sharing site YouTube. The Democratic Party installment took place in Charleston, South Carolina and aired on July 23, 2007. The Republican Party installment
took place in St. Petersburg, Florida and aired on November 28, 2007.
</item 36>

<item 37>
Battle of Long Island
The Battle of Long Island is also known as the Battle of Brooklyn and the Battle of Brooklyn Heights. It was fought on August 27, 1776 and was the first major
battle of the American Revolutionary War to take place after the United States declared its independence on July 4, 1776. It was a victory for the British Army
and the beginning of a successful campaign that gave them control of the strategically important city of New York. In terms of troop deployment and fighting, it
was the largest battle of the entire war.
</item 37>

<item 38>
John Kerry
During the night of December 2 and early morning of December 3, 1968, Kerry was in charge of a small boat operating near a peninsula north of Cam Ranh Bay
together with a Swift boat (PCF-60). According to Kerry and the two crewmen who accompanied him that night, Patrick Runyon and William Zaladonis, they surprised
a group of Vietnamese men unloading sampans at a river crossing, who began running and failed to obey an order to stop. As the men fled, Kerry and his crew
opened fire on the sampans and destroyed them, then rapidly left. During this encounter, Kerry received a shrapnel wound in the left arm above the elbow. It was
for this injury that Kerry received his first Purple Heart Medal.
</item 38>

<item 39>
This Divided State
This Divided State is a documentary film by first-time filmmaker Steven Greenstreet that details the conflict that erupted at Utah Valley State College, now
called Utah Valley University, when controversial figure Michael Moore was scheduled to come speak on campus shortly before the 2004 presidential election.
</item 39>

<item 40>
Battle of the Chesapeake
The Battle of the Chesapeake, also known as the Battle of the Virginia Capes or simply the Battle of the Capes, was a crucial naval battle in the American
Revolutionary War that took place near the mouth of Chesapeake Bay on 5 September 1781. The combatants were a British fleet led by Rear Admiral Sir Thomas
Graves and a French fleet led by Rear Admiral Francois Joseph Paul, the Comte de Grasse. The battle was strategically decisive, in that it prevented the Royal
Navy from reinforcing or evacuating the forces of Lieutenant General Lord Cornwallis at Yorktown, Virginia. The French were able to achieve control of the sea
lanes against the British, allowing them to provide the Franco - American army with siege artillery and French reinforcements -- all of which proved decisive in
the Siege of Yorktown, effectively securing independence for the Thirteen Colonies.
</item 40>

<item 41>
2004 United States presidential election
Bush focused his campaign on national security, presenting himself as a decisive leader and contrasted Kerry as a "flip-flopper." This strategy was designed to
convey to American voters the idea that Bush could be trusted to be tough on terrorism while Kerry would be "uncertain in the face of danger." Bush (just as his
father did with Dukakis in the 1988 election) also sought to portray Kerry as a "Massachusetts liberal" who was out of touch with mainstream Americans. One of
Kerry's slogans was "Stronger at home, respected in the world." This advanced the suggestion that Kerry would pay more attention to domestic concerns; it also
encapsulated Kerry's contention that Bush had alienated American allies by his foreign policy.
</item 41>

<item 42>
John Kerry
Most analyses place Kerry's voting record on the left within the Senate Democratic caucus. During the 2004 presidential election he was portrayed as a staunch
liberal by conservative groups and the Bush campaign, who often noted that in 2003 Kerry was rated the National Journal's top Senate liberal. However, that
rating was based only upon voting on legislation within that past year. In fact, in terms of career voting records, the National Journal found that Kerry is the
11th most liberal member of the Senate. Most analyses find that Kerry is at least slightly more liberal than the typical Democratic Senator. Kerry has stated
that he opposes privatizing Social Security, supports abortion rights for adult women and minors, supports same-sex marriage, opposes capital punishment except
for terrorists, supports most gun control laws, and is generally a supporter of trade agreements. Kerry supported the North American Free Trade Agreement and
Most Favored Nation status for China, but opposed the Central American Free Trade Agreement.[citation needed]
</item 42>

<item 43>
2008 United States presidential election
The United States presidential election of 2008 was the 56th quadrennial presidential election. It was held on Tuesday, November 4, 2008. The Democratic ticket
of Barack Obama, a Senator from Illinois, and Joe Biden, a long - time Senator from Delaware, defeated the Republican ticket of Senator John McCain of Arizona
and Governor Sarah Palin of Alaska. Obama became the first African American ever to be elected as president.
</item 43>

<item 44>
Gulf War
The Gulf War (2 August 1990 -- 28 February 1991), codenamed Operation Desert Shield (2 August 1990 -- 17 January 1991) for operations leading to the buildup of
troops and defence of Saudi Arabia and Operation Desert Storm (17 January 1991 -- 28 February 1991) in its combat phase, was a war waged by coalition forces
from 35 nations led by the United States against Iraq in response to Iraq's invasion and annexation of Kuwait.
</item 44>

<item 45>
Battle of Bunker Hill
The battle was a tactical victory for the British, but it proved to be a sobering experience for them, involving many more casualties than the Americans had
incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular army troops in battle.
Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties were comparatively much
fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 45>

<item 46>
2004 United States presidential election
In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island
primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only
slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed
suit a couple weeks later. Kuninch did not leave the race officially until July.
</item 46>

<item 47>
Real Time with Bill Maher
Season Episodes Originally aired First aired Last aired 20 February 21, 2003 (2003 - 02 - 21) September 26, 2003 (2003 - 09 - 26) 23 January 16, 2004 (2004 - 01
- 16) November 5, 2004 (2004 - 11 - 05) 23 February 18, 2005 (2005 - 02 - 18) November 4, 2005 (2005 - 11 - 04) 24 February 17, 2006 (2006 - 02 - 17) November
17, 2006 (2006 - 11 - 17) 5 24 February 16, 2007 (2007 - 02 - 16) November 2, 2007 (2007 - 11 - 02) 6 27 January 11, 2008 (2008 - 01 - 11) November 14, 2008
(2008 - 11 - 14) 7 31 February 20,
</item 47>

<item 48>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 48>

<item 49>
John Kerry
On April 22, 1971, Kerry appeared before a U.S. Senate committee hearing on proposals relating to ending the war. The day after this testimony, Kerry
participated in a demonstration with thousands of other veterans in which he and other Vietnam War veterans threw their medals and service ribbons over a fence
erected at the front steps of the United States Capitol building to dramatize their opposition to the war. Jack Smith, a Marine, read a statement explaining why
the veterans were returning their military awards to the government. For more than two hours, almost 1000 angry veterans tossed their medals, ribbons, hats,
jackets, and military papers over the fence. Each veteran gave his or her name, hometown, branch of service and a statement. Kerry threw some of his own
decorations and awards as well as some given to him by other veterans to throw. As Kerry threw his decorations over the fence, his statement was: "I'm not doing
this for any violent reasons, but for peace and justice, and to try and make this country wake up once and for all."
</item 49>
=== END ITEM id=8dfe0f2fb134dc1d ===

=== ITEM id=056c4627dea9aa43 ===
Gold sentences and facts:
Sentence 0: In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
  Fact 0.0: In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife.
  Fact 0.1: At the May 1601 General Assembly, proposals were put forward for a new translation of the Bible into English.
  Fact 0.2: Two years after May 1601, King James VI of Scotland ascended to the throne of England.
  Fact 0.3: After ascending the English throne, King James VI of Scotland became King James I of England.
Sentence 1: Macbeth (/ məkˈbɛθ /; full title The Tragedy of Macbeth) is a tragedy by William Shakespeare; it is thought to have been first performed in 1606. It dramatises the damaging physical and psychological effects of political ambition on those who seek power for its own sake. Of all the plays that Shakespeare wrote during the reign of James I, who was patron of Shakespeare's acting company, Macbeth most clearly reflects the playwright's relationship with his sovereign. It was first published in the Folio of 1623, possibly from a prompt book, and is Shakespeare's shortest tragedy.
  Fact 1.0: Macbeth is a tragedy by William Shakespeare.
  Fact 1.1: The full title of Macbeth is The Tragedy of Macbeth.
  Fact 1.2: Macbeth is thought to have been first performed in 1606.
  Fact 1.3: Macbeth dramatises the damaging physical and psychological effects of political ambition on those who seek power for its own sake.
  Fact 1.4: Macbeth was written during the reign of James I.
  Fact 1.5: James I was patron of Shakespeare's acting company.
  Fact 1.6: Of all the plays Shakespeare wrote during the reign of James I, Macbeth most clearly reflects the playwright's relationship with his sovereign.
  Fact 1.7: Macbeth was first published in the Folio of 1623.
  Fact 1.8: The Folio of 1623 publication of Macbeth possibly came from a prompt book.
  Fact 1.9: Macbeth is Shakespeare's shortest tragedy.

Retrieved items:
<item 1>
King James Version
In May 1601, King James VI of Scotland attended the General Assembly of the Church of Scotland at St Columba's Church in Burntisland, Fife, at which proposals
were put forward for a new translation of the Bible into English. Two years later, he ascended to the throne of England as King James I of England.
</item 1>

<item 2>
Macbeth, King of Scotland
In Shakespeare's play, which is based mainly upon Raphael Holinshed's account, Macbeth is initially a valorous and loyal general to the elderly King Duncan.
After being flattered by Three Witches and his own wife, Macbeth rationalizes that murdering his king and usurping the throne is the right thing to do.
Ultimately, however, the prophecies of the witches prove misleading, and Macbeth alienates the nobility of Scotland and is defeated in battle by Prince Malcolm.
As the King's armies disintegrate he encounters Macduff, a refugee nobleman whose wife and children had earlier been murdered by Macbeth's death squads. Upon
realizing that he will die if he duels Macduff, Macbeth at first refuses to do so. But when Macduff explains that if Macbeth surrenders he will be subjected to
ridicule by his former subjects, Macbeth vows, ``I will not yield to kiss the ground before young Malcolm's feet, to be baited by a rabble's curse. ''He chooses
instead to fight Macduff to the death. Macbeth is then slain and beheaded and the play ends with Prince Malcolm planning his coronation at Scone.
</item 2>

<item 3>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene (Banquet Scene), causing Macbeth to react with alarm during a public feast.
</item 3>

<item 4>
Macbeth
A battle culminates in Macduff's confrontation with Macbeth, who kills Young Siward in combat. The English forces overwhelm his army and castle. Macbeth boasts
that he has no reason to fear Macduff, for he can not be killed by any man born of woman. Macduff declares that he was ``from his mother's womb / Untimely
ripp'd ''(V. 8.15 -- 16), (i.e., born by Caesarean section) and is not`` of woman born'' (an example of a literary quibble), fulfilling the second prophecy.
Macbeth realises too late that he has misinterpreted the witches' words. Though he realises that he is doomed, he continues to fight. Macduff kills and beheads
him, thus fulfilling the remaining prophecy.
</item 4>

<item 5>
Macbeth
Macbeth (/ məkˈbɛθ /; full title The Tragedy of Macbeth) is a tragedy by William Shakespeare; it is thought to have been first performed in 1606. It dramatises
the damaging physical and psychological effects of political ambition on those who seek power for its own sake. Of all the plays that Shakespeare wrote during
the reign of James I, who was patron of Shakespeare's acting company, Macbeth most clearly reflects the playwright's relationship with his sovereign. It was
first published in the Folio of 1623, possibly from a prompt book, and is Shakespeare's shortest tragedy.
</item 5>

<item 6>
Banquo
Lord Banquo , the Thane of Lochaber, is a character in William Shakespeare's 1606 play "Macbeth". In the play, he is at first an ally to Macbeth (both are
generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will not
be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered by two hired assassins;
Banquo's son, Fleance, escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 6>

<item 7>
King James Version
It was first printed by Robert Barker, the King's Printer, and was the third translation into English approved by the English Church authorities: The first had
been the Great Bible, commissioned in the reign of King Henry VIII (1535), and the second had been the Bishops' Bible, commissioned in the reign of Queen
Elizabeth I (1568). In January 1604, King James I convened the Hampton Court Conference, where a new English version was conceived in response to the problems
of the earlier translations perceived by the Puritans, a faction of the Church of England. The translation is noted for its ``majesty of style '', and has been
described as one of the most important books in English culture and a driving force in the shaping of the English - speaking world.
</item 7>

<item 8>
William Shakespeare
William Shakespeare (/ ˈʃeɪkspɪər /; 26 April 1564 (baptised) -- 23 April 1616) was an English poet, playwright and actor, widely regarded as the greatest
writer in the English language and the world's pre-eminent dramatist. He is often called England's national poet and the ``Bard of Avon ''. His extant works,
including collaborations, consist of approximately 39 plays, 154 sonnets, two long narrative poems and a few other verses, some of uncertain authorship. His
plays have been translated into every major living language and are performed more often than those of any other playwright.
</item 8>

<item 9>
Banquo
Lord Banquo / ˈbæŋkwoʊ /, the Thane of Lochaber, is a character in William Shakespeare's 1606 play Macbeth. In the play, he is at first an ally to Macbeth (both
are generals in the King's army) and they meet the Three Witches together. After prophesying that Macbeth will become king, the witches tell Banquo that he will
not be king himself, but that his descendants will be. Later, Macbeth in his lust for power sees Banquo as a threat and has him murdered; Banquo's son, Fleance,
escapes. Banquo's ghost returns in a later scene, causing Macbeth to react with alarm during a public feast.
</item 9>

<item 10>
Macbeth
While Duncan is asleep, Macbeth stabs him, despite his doubts and a number of supernatural portents, including a hallucination of a bloody dagger. He is so
shaken that Lady Macbeth has to take charge. In accordance with her plan, she frames Duncan's sleeping servants for the murder by placing bloody daggers on
them. Early the next morning, Lennox, a Scottish nobleman, and Macduff, the loyal Thane of Fife, arrive. A porter opens the gate and Macbeth leads them to the
king's chamber, where Macduff discovers Duncan's body. Macbeth murders the guards to prevent them from professing their innocence, but claims he did so in a fit
of anger over their misdeeds. Duncan's sons Malcolm and Donalbain flee to England and Ireland, respectively, fearing that whoever killed Duncan desires their
demise as well. The rightful heirs' flight makes them suspects and Macbeth assumes the throne as the new King of Scotland as a kinsman of the dead king. Banquo
reveals this to the audience, and while sceptical of the new King Macbeth, he remembers the witches' prophecy about how his own descendants would inherit the
throne; this makes him suspicious of Macbeth.
</item 10>
=== END ITEM id=056c4627dea9aa43 ===

=== ITEM id=4541b1e9b37dee6a ===
Gold sentences and facts:
Sentence 0: Although the city lost the status of state capital to Columbia in 1786, Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years. The invention of the cotton gin in 1793 revolutionized the processing of this crop, making short-staple cotton profitable. It was more easily grown in the upland areas, and cotton quickly became South Carolina's major export commodity. The Piedmont region was developed into cotton plantations, to which the sea islands and Lowcountry were already devoted. Slaves were also the primary labor force within the city, working as domestics, artisans, market workers, and laborers.
  Fact 0.0: Charleston lost the status of state capital to Columbia in 1786.
  Fact 0.1: Charleston became even more prosperous in the plantation-dominated economy of the post-Revolutionary years.
  Fact 0.2: The invention of the cotton gin in 1793 revolutionized the processing of cotton.
  Fact 0.3: The cotton gin made short-staple cotton profitable.
  Fact 0.4: Short-staple cotton was more easily grown in the upland areas.
  Fact 0.5: Cotton quickly became South Carolina's major export commodity.
  Fact 0.6: The Piedmont region was developed into cotton plantations.
  Fact 0.7: The sea islands and Lowcountry were already devoted to cotton plantations.
  Fact 0.8: Slaves were the primary labor force within Charleston.
  Fact 0.9: Slaves in Charleston worked as domestics, artisans, market workers, and laborers.
Sentence 1: Forest Acres is a city in Richland County, South Carolina, United States. The population was 10,361 at the 2010 census. It is part of the Columbia, South Carolina, Metropolitan Statistical Area.
  Fact 1.0: Forest Acres is a city in Richland County, South Carolina, United States.
  Fact 1.1: The population of Forest Acres was 10,361 at the 2010 census.
  Fact 1.2: Forest Acres is part of the Columbia, South Carolina, Metropolitan Statistical Area.
Sentence 2: WWNQ is a radio station licensed to Forest Acres, South Carolina, serving the Columbia, South Carolina market. Owned by Midlands Media Group LLC, the station broadcasts a country music format branded as 94.3 The Dude.
  Fact 2.0: WWNQ is a radio station licensed to Forest Acres, South Carolina.
  Fact 2.1: WWNQ serves the Columbia, South Carolina market.
  Fact 2.2: WWNQ is owned by Midlands Media Group LLC.
  Fact 2.3: WWNQ broadcasts a country music format.
  Fact 2.4: WWNQ's format is branded as 94.3 The Dude.
Sentence 3: By 1736, there were 100 houses and as many as 450 settlers in the new town. The settlers were primarily French and German speaking Swiss Protestants from Neuchâtel and Geneva. At its peak the town likely had fewer than 600 residents. But the settlement suffered from disease and an unhealthy atmosphere. The settlers also had difficulties due to overlapping land grants. Over the next few decades many of them moved on to other towns in South Carolina, or the newly developing Georgia.
  Fact 3.0: By 1736, there were 100 houses in the new town.
  Fact 3.1: By 1736, there were as many as 450 settlers in the new town.
  Fact 3.2: The settlers were primarily French and German speaking Swiss Protestants.
  Fact 3.3: The settlers came from Neuchâtel and Geneva.
  Fact 3.4: At its peak, the town likely had fewer than 600 residents.
  Fact 3.5: The settlement suffered from disease and an unhealthy atmosphere.
  Fact 3.6: The settlers had difficulties due to overlapping land grants.
  Fact 3.7: Over the next few decades, many settlers moved on to other towns in South Carolina.
  Fact 3.8: Over the next few decades, many settlers moved on to the newly developing Georgia.

Retrieved items:
<item 1>
County Line Bowstring
The County Line Bowstring is a bridge located near unincorporated Hollis, Kansas, United States, that is listed on the National Register of Historic Places. It
spans West Creek on the border between Cloud and Republic counties and has a wooden deck with a bowstring pony truss.
</item 1>

<item 2>
Randolph County, Illinois
Owing to its role in the state's history, the county motto is "Where Illinois Began." It contains the historically important village of Kaskaskia, Illinois's
first capital.
</item 2>

<item 3>
Interstate 182 Bridge
The Interstate 182 (I-182) Bridge, formally known as the Lee-Volpentest Bridges is the collective name for a pair of bridges carrying Interstate 182 over the
Columbia River between Pasco and Richland in the U.S. state of Washington. They are named after Glenn C. Lee, publisher of the "Tri-City Herald", and Sam
Volpentest, a prominent local businessman. It is one of three bridges connecting Pasco to the other members of the Tri-Cities of Washington (Kennewick and
Richland), along with the Cable Bridge and the Blue Bridge.
</item 3>

<item 4>
South Portsmouth, Kentucky
South Portsmouth is an unincorporated community in Greenup County, Kentucky, United States. South Portsmouth is located on the Ohio River across from
Portsmouth, Ohio and west of South Shore, Kentucky. Kentucky Route 8 passes through the community.
</item 4>

<item 5>
Conway, Pennsylvania
Conway is a borough in Beaver County, Pennsylvania, United States, located along the Ohio River. At the 2010 census, the borough had a total population of
2,176.
</item 5>

<item 6>
Cincinnati Southern Bridge
The Cincinnati Southern Bridge, officially the Cincinnati Southern Railroad Swinging Truss Bridge, is a swing bridge that carries the Norfolk Southern Railway
over the Ohio River between Cincinnati, Ohio and Ludlow, Kentucky in the United States. The bridge is composed of four through truss spans: a main span on the
northern side of the bridge, a currently unused swing span on the southern side, and two additional spans over the main shipping channels in the center of the
bridge. The bridge crosses the Ohio River just downstream from downtown Cincinnati, and can be seen clearly from the lower level of the nearby Brent Spence
Bridge.
</item 6>

<item 7>
Purrysburg, South Carolina
By 1736, there were 100 houses and as many as 450 settlers in the new town. The settlers were primarily French and German speaking Swiss Protestants from
Neuchâtel and Geneva. At its peak the town likely had fewer than 600 residents. But the settlement suffered from disease and an unhealthy atmosphere. The
settlers also had difficulties due to overlapping land grants. Over the next few decades many of them moved on to other towns in South Carolina, or the newly
developing Georgia.
</item 7>

<item 8>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 8>

<item 9>
Worthington, Ohio
Worthington is a city in Franklin County, Ohio, United States, and is a northern suburb of the larger Columbus. The population was 13,575 at the 2010 census.
The city was founded in 1803 by the Scioto Company led by James Kilbourne, who was later elected to the United States House of Representatives, and named in
honor of Thomas Worthington, who later became governor of Ohio.
</item 9>

<item 10>
Nottingham, West Virginia
Nottingham is an unincorporated community in Pocahontas County, West Virginia, United States. Nottingham is located on the Greenbrier River south-southeast of
Durbin.
</item 10>

<item 11>
Ohio River
The river then follows a roughly southwest and then west - northwest course until Cincinnati, before bending to a west - southwest course for most of its
length. The course forms the northern borders of West Virginia and Kentucky; and the southern borders of Ohio, Indiana and Illinois, until it joins the
Mississippi River at the city of Cairo, Illinois.
</item 11>

<item 12>
David, Kentucky
David is an unincorporated community and coal town in Floyd County, Kentucky, United States along County Route 404. Located in the Appalachian Mountains, it
lies approximately southeast of Lexington. The town was named for David L. Francis, president of Princess Elkhorn Coal Company which originally built and owned
the town. It bears the postal ZIP code 41616. The U.S. Census of 2000 recorded a population of 435.
</item 12>

<item 13>
Piranshahr
Piranshahr (Persian: پیرانشهر‎; Kurdish: پیرانشه‌هر‎ ;Azerbaijani: پیرانشهر‎‎  Kurmancî Kurdish: Pîranşahr) is a city located in West Azarbaijan Province in
west Iran. It is the capital of Piranshahr County.Piranshahr is the center of the traditional region of Mokrian.Piranshahr is one of the Iran's oldest cities
and its foundations date back to the pre-Islamic era of Iran and the emergence of the kingdom of Media.
</item 13>

<item 14>
Jefferson Memorial Forest
The Jefferson Memorial Forest is a forest located in southwest Louisville, Kentucky, in the Knobs region of Kentucky. At , it is the largest municipal urban
forest in the United States.
</item 14>

<item 15>
Carroll Lee Cropper Bridge
The Carroll Lee Cropper Bridge is a continuous steel arch-shaped truss bridge over the Ohio River between Indiana and Kentucky. Built in 1977, the four-lane
arched truss span provides a western Ohio River crossing for the Interstate 275 beltway around the Cincinnati area. The section of Interstate 275 on the Cropper
bridge is the only Interstate highway in the Cincinnati, Ohio area that goes between Indiana and Kentucky. The bridge is the only highway bridge crossing for
west of the Cincinnati downtown area. The Markland Locks and Dam, which carries Indiana State Road 101 and Kentucky Route 1039, is south and west of the Cropper
Bridge.
</item 15>

<item 16>
Lancaster Crossing
Lancaster Crossing, also known as Indian Ford, Pecos Crossing, Solomon's Ford, Crossing of the Pecos, Crossing Rio Pecos, Ferry of the Pecos, and Ford Canyon
Crossing, is an historic ford and ferry on the Pecos River, between Crockett County and Pecos County just southeast of Sheffield, Texas. Named after nearby Fort
Lancaster, it is one of the few natural fords on the Pecos River, otherwise known for its steep banks that made crossing difficult.
</item 16>

<item 17>
Oklahoma, Clearfield County, Pennsylvania
Oklahoma is a census-designated place located in Sandy Township, Clearfield County, in the state of Pennsylvania. As of the 2010 census the population was 782.
It is bordered to the northwest by the city of DuBois.
</item 17>

<item 18>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 18>

<item 19>
Wyoming, Delaware
Wyoming is a town in Kent County, Delaware, United States. It was named after the Wyoming Valley in Pennsylvania. It is part of the Dover, Delaware Metropolitan
Statistical Area. The population was 1,313 at the 2010 census.
</item 19>

<item 20>
Kirtley, Kentucky
Kirtley is an unincorporated community in Ohio County, Kentucky, United States. Kirtley is located near the Green River in western Ohio County, west-northwest
of Centertown.
</item 20>

<item 21>
Monroe City, Indiana
Monroe City is a town in Harrison Township, Knox County, Indiana, United States. The population was 545 at the 2010 census.
</item 21>

<item 22>
Glasgow, Delaware
Glasgow is a census-designated place (CDP) in New Castle County, Delaware, United States. The population was 14,303 at the 2010 census.
</item 22>

<item 23>
WJYM
WJYM is an American radio station licensed to broadcast from Bowling Green, Ohio. Its studios and transmitter are located in Lime City near Perrysburg, and the
station serves the Toledo metropolitan area.
</item 23>

<item 24>
Plymouth
Plymouth lies between the River Plym to the east and the River Tamar to the west; both rivers flow into the natural harbour of Plymouth Sound. Since 1967, the
unitary authority of Plymouth has included the, once independent, towns of Plympton and Plymstock which lie along the east of the River Plym. The River Tamar
forms the county boundary between Devon and Cornwall and its estuary forms the Hamoaze on which is sited Devonport Dockyard.
</item 24>

<item 25>
Butler Township, Knox County, Ohio
Butler Township is one of the twenty-two townships of Knox County, Ohio, United States. The 2010 census found 1,171 people in the township.
</item 25>

<item 26>
Baranya County
The county lies in southern Hungary, on the border with Croatia. The River Drava forms part of its southern border, and the River Danube its eastern border. It
shares borders with the Hungarian counties Somogy, Tolna, and Bács-Kiskun. The capital of Baranya county is Pécs.
</item 26>

<item 27>
Peggy Littleton
Peggy "Peg" Littleton is the county commissioner for Colorado Springs, Colo., the second-largest city in Colorado and the 41st-largest city in the United
States. Her Commissioner District 5 is a jurisdiction of El Paso County, Colo., the state's most populous county.
</item 27>

<item 28>
Fort Mitchell, Kentucky
Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
</item 28>

<item 29>
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 29>

<item 30>
Rush Center, Kansas
Rush Center is a city in Rush County, Kansas, United States. As of the 2010 census, the city population was 170.
</item 30>

<item 31>
Haysville, Pennsylvania
Haysville is a borough in Allegheny County, Pennsylvania, U.S., along the Ohio River. The population was 70 according to the 2010 census, making it the
least-populated municipality (out of 130) in Allegheny County.
</item 31>

<item 32>
Hunts Run
Hunts Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson
Township. Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain
Formation, and the Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, the Morris
association, and the Oquaga association.
</item 32>

<item 33>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 33>

<item 34>
Cumberland River
Although the Cumberland River basin is predominantly rural, there are also some large cities on the river, including Nashville and Clarksville, both in
Tennessee. In addition, the river system has been extensively developed for flood control, with major dams impounding both the main stem and many of its
important tributaries.
</item 34>

<item 35>
Briar Creek (Susquehanna River tributary)
Briar Creek is a tributary of the Susquehanna River in Columbia County, Pennsylvania, in the United States. It is in length. The stream has a watershed area of
33.0 square miles. It flows through Briar Creek Township and the borough of Briar Creek. The area near the creek was originally inhabited by the Lenni Lenape
and the Shawanese. European settlers arrived in the 1770s.
</item 35>

<item 36>
Powwow Pond
Powwow Pond is a water body in Rockingham County in southeastern New Hampshire, United States. The outlet of the pond is located in the town of East Kingston,
but most of the lake lies in the town of Kingston. The Powwow River, the outlet of the pond, flows to the Merrimack River in Amesbury, Massachusetts.
</item 36>

<item 37>
Warren, Kentucky
Warren is an unincorporated community and coal town in Knox County, Kentucky, United States. It was also known as Cumberland Station.
</item 37>

<item 38>
Hammersley Fork
Hammersley Fork (also known as Hammersley Fork Creek) is a tributary of Kettle Creek in Potter County and Clinton County, Pennsylvania, in the United States. It
is approximately long and flows through Warton Township in Potter County and Leidy Township in Clinton County. The watershed of the stream has an area of . The
main rock formation in the watershed is the Pottsville Formation. A number of bridges cross the stream.
</item 38>

<item 39>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 39>

<item 40>
Jennings Randolph Bridge
The Jennings Randolph Bridge, built in 1977, is the largest Pratt truss bridge in North America. It spans over the Ohio River between Chester, West Virginia and
East Liverpool, Ohio. The bridge is located on U.S. Route 30 and is named after U.S. Senator Jennings Randolph (D-WV). It replaced the 1897 Chester Bridge.
</item 40>

<item 41>
Virginia
Virginia has a total area of , including of water, making it the 35th-largest state by area. Virginia is bordered by Maryland and Washington, D.C. to the north
and east; by the Atlantic Ocean to the east; by North Carolina to the south; by Tennessee to the southwest; by Kentucky to the west; and by West Virginia to the
north and west. Virginia's boundary with Maryland and Washington, D.C. extends to the low-water mark of the south shore of the Potomac River. The southern
border is defined as the 36° 30′ parallel north, though surveyor error led to deviations of as much as three arcminutes. The border with Tennessee was not
settled until 1893, when their dispute was brought to the U.S. Supreme Court.
</item 41>

<item 42>
Richmond, Virginia
Richmond is located at 37°32′N 77°28′W﻿ / ﻿37.533°N 77.467°W﻿ / 37.533; -77.467 (37.538, −77.462). According to the United States Census Bureau, the city has a
total area of 62 square miles (160 km2), of which 60 square miles (160 km2) is land and 2.7 square miles (7.0 km2) of it (4.3%) is water. The city is located in
the Piedmont region of Virginia, at the highest navigable point of the James River. The Piedmont region is characterized by relatively low, rolling hills, and
lies between the low, sea level Tidewater region and the Blue Ridge Mountains. Significant bodies of water in the region include the James River, the Appomattox
River, and the Chickahominy River.
</item 42>

<item 43>
Agriculture in Pennsylvania
Historically, different geographic locations in Pennsylvania were centers for different forms of agricultural production, with fruit production occurring in the
Adams County region, fruit and vegetables in the Lake Erie region, and potatoes in the Lehigh County region. Modern agricultural production in Pennsylvania
includes corn, wheat, oats, barley, sorghum, soybeans, tobacco, sunflowers, potatoes, and sweet potatoes.
</item 43>

<item 44>
Proctorville, Ohio
Proctorville is a village in Lawrence County, Ohio, United States, along the Ohio River. The population was 574 at the 2010 census. The East End Bridge connects
Proctorville to Huntington, West Virginia across the Ohio River.
</item 44>

<item 45>
Shippingport, Pennsylvania
Shippingport is a borough in Beaver County, Pennsylvania, United States, located along the Ohio River. The population was 214 at the 2010 census.
</item 45>

<item 46>
Pleasant Hill, Nevada County, Arkansas
Pleasant Hill is an unincorporated community in Nevada County, Arkansas, United States. Pleasant Hill is located on Arkansas Highway 19, north-northwest of
Prescott.
</item 46>

<item 47>
Columbus (town), Wisconsin
Columbus is a town in Columbia County, Wisconsin, United States. The population was 711 at the 2000 census. The city of Columbus lies mostly with the town
boundaries.
</item 47>

<item 48>
Pine Mountain State Resort Park
Pine Mountain State Resort Park is a Kentucky state park located in Bell County, Kentucky, United States. The park opened in 1924 as Kentucky's first state
park. Each spring, the park hosts the annual Kentucky Mountain Laurel Festival, as it has since 1933. A portion of the park is also a legally dedicated nature
preserve by the Office of Kentucky Nature Preserves.
</item 48>

<item 49>
Pinckneyville, Illinois
Pinckneyville is a city in and the county seat of Perry County, Illinois, United States. The population was 5,464 at the 2000 census. It is named for Charles
Cotesworth Pinckney, an early American diplomat and presidential candidate.
</item 49>

<item 50>
Blooming Grove, Ohio
Blooming Grove is an unincorporated community in northeastern North Bloomfield Township, Morrow County, Ohio, United States. The community is located at the
junction of State Route 97 and Morrow County Road 20. The nearest city is Galion, Ohio, located to the northwest. Mount Gilead, the county seat of Morrow
County, is located southwest of Blooming Grove on State Route 61.
</item 50>
=== END ITEM id=4541b1e9b37dee6a ===
