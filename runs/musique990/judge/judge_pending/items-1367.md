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

=== ITEM id=4909d1d2c6c8cd25 ===
Gold sentences and facts:
Sentence 0: The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
  Fact 0.0: The Senate is currently composed of 51 Republicans.
  Fact 0.1: The Senate is currently composed of 47 Democrats.
  Fact 0.2: The Senate is currently composed of 2 independents.
  Fact 0.3: Both independents caucus with the Democrats.
Sentence 1: The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster, requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin their duties.
  Fact 1.0: The heads of the executive departments are nominated by the President.
  Fact 1.1: All other federal agency heads are nominated by the President.
  Fact 1.2: Nominees are presented to the Senate for confirmation or rejection by a simple majority.
  Fact 1.3: Before the use of the "nuclear option" during the 113th US Congress, nominees could have been blocked by filibuster.
  Fact 1.4: Before the use of the "nuclear option" during the 113th US Congress, cloture had to be invoked by a supermajority to further consideration.
  Fact 1.5: If approved, nominees receive their commission scroll, are sworn in, and then begin their duties.
Sentence 2: Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy. This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as well as the second consecutive midterm election where party control of the said chamber changed hands. Notable freshmen included future Senators Cory Gardner, Todd Young, James Lankford, and Tim Scott, future Governor of Delaware John Carney, future Director of the Office of Management and Budget Mick Mulvaney, future Secretary of State Mike Pompeo, future Lieutenant Governor of Arkansas Tim Griffin, and future Louisiana Attorney General Jeff Landry.
  Fact 2.0: Republicans regained control of the House that they had lost in the 2006 midterm elections.
  Fact 2.1: Republicans picked up a net total of 63 seats in the 2010 election.
  Fact 2.2: The 2010 election erased the gains Democrats made in 2006 and 2008.
  Fact 2.3: The sitting US President's party usually loses seats in a midterm election.
  Fact 2.4: The 2010 election resulted in the highest loss of a party in a House midterm election since 1938.
  Fact 2.5: The 2010 election produced the largest House swing since 1948.
  Fact 2.6: The 2010 election was the Republicans' largest gain in House seats since 1938.
  Fact 2.7: Republicans gained the most in New York state, where they picked up six seats.
  Fact 2.8: In New York, Republicans defeated five incumbents.
  Fact 2.9: In New York, Republicans won an open Democratic district.
  Fact 2.10: The heavy Democratic losses were attributed to anger with President Obama.
  Fact 2.11: The heavy Democratic losses were attributed to opposition to the Affordable Care Act.
  Fact 2.12: The heavy Democratic losses were attributed to large budget deficits and the weak economy.
  Fact 2.13: 2010 was the third consecutive midterm election in a president's first term where the Republican Party made gains in the House of Representatives.
  Fact 2.14: 2010 was the second consecutive midterm election where party control of the House changed hands.
  Fact 2.15: Cory Gardner, Todd Young, James Lankford, and Tim Scott were notable freshmen who were future Senators.
  Fact 2.16: John Carney was a notable freshman who was the future Governor of Delaware.
  Fact 2.17: Mick Mulvaney was a notable freshman who was the future Director of the Office of Management and Budget.
  Fact 2.18: Mike Pompeo was a notable freshman who was the future Secretary of State.
  Fact 2.19: Tim Griffin was a notable freshman who was the future Lieutenant Governor of Arkansas.
  Fact 2.20: Jeff Landry was a notable freshman who was the future Louisiana Attorney General.

Retrieved items:
<item 1>
Political party
The UK political system, while technically a multi-party system, has functioned generally as a two-party (sometimes called a "two-and-a-half party") system;
since the 1920s the two largest political parties have been the Conservative Party and the Labour Party. Before the Labour Party rose in British politics the
Liberal Party was the other major political party along with the Conservatives. Though coalition and minority governments have been an occasional feature of
parliamentary politics, the first-past-the-post electoral system used for general elections tends to maintain the dominance of these two parties, though each
has in the past century relied upon a third party to deliver a working majority in Parliament. (A plurality voting system usually leads to a two-party system, a
relationship described by Maurice Duverger and known as Duverger's Law.) There are also numerous other parties that hold or have held a number of seats in
Parliament.
</item 1>

<item 2>
Konrad Adenauer
Konrad Hermann Joseph Adenauer (German: (ˈkɔnʁaːt ˈhɛɐ̯man ˈjoːzəf ˈaːdəˌnaʊ̯ɐ) (listen); 5 January 1876 -- 19 April 1967) was a German statesman who served as
the first Chancellor of the Federal Republic of Germany (West Germany) from 1949 to 1963. He led his country from the ruins of World War II to a productive and
prosperous nation that forged close relations with France, the United Kingdom and the United States. During his years in power West Germany achieved democracy,
stability, international respect and economic prosperity (``Wirtschaftswunder '', German for`` economic miracle''). He was the first leader of the Christian
Democratic Union (CDU), a Christian Democratic party that under his leadership became one of the most influential parties in the country.
</item 2>

<item 3>
Borten's Cabinet
Borten's Cabinet governed Norway between 12 October 1965 and 17 March 1971. The cabinet wes led by Per Borten and consisted of the Conservative Party, the
Centre Party, the Liberal Party and the Christian Democratic Party. It had the following composition:
</item 3>

<item 4>
1824 United States presidential election
The United States presidential election of 1824 was the tenth quadrennial presidential election, held from Tuesday, October 26, to Thursday, December 2, 1824.
John Quincy Adams was elected President on February 9, 1825. The election was the only one in history to be decided by the House of Representatives under the
provisions of the Twelfth Amendment to the United States Constitution after no candidate secured a majority of the electoral vote. It was also the first U.S.
presidential election where the popular vote was recorded, and the only presidential election in which the candidate who received a plurality of electoral votes
(Andrew Jackson) did not become President, a source of great bitterness for Jackson and his supporters, who proclaimed the election of Adams a corrupt bargain.
</item 4>

<item 5>
Political party
More commonly, in cases where there are three or more parties, no one party is likely to gain power alone, and parties work with each other to form coalition
governments. This has been an emerging trend in the politics of the Republic of Ireland since the 1980s and is almost always the case in Germany on national and
state level, and in most constituencies at the communal level. Furthermore, since the forming of the Republic of Iceland there has never been a government not
led by a coalition (usually of the Independence Party and one other (often the Social Democratic Alliance). A similar situation exists in the Republic of
Ireland; since 1989, no one party has held power on its own. Since then, numerous coalition governments have been formed. These coalitions have been exclusively
led by one of either Fianna Fáil or Fine Gael. Political change is often easier with a coalition government than in one-party or two-party dominant
systems.[dubious – discuss] If factions in a two-party system are in fundamental disagreement on policy goals, or even principles, they can be slow to make
policy changes, which appears to be the case now in the U.S. with power split between Democrats and Republicans.
</item 5>

<item 6>
Hung parliament
Since the elections of 1929, there have been three general elections that resulted in hung parliaments in the UK.  The first was the election in February 1974,
and the ensuing parliament lasted only until October. The second was the May 2010 election, the result of which was a hung parliament with the Conservative
party as the largest single party. The results for the 3 main parties were: Conservatives 306, Labour 258, Liberal Democrats 57. The third one resulted from the
snap election held in June 2017 that had been called for by Theresa May in order to strengthen her majority heading into Brexit negotiations later in 2017.
However, this election backfired on May and her Conservative Party, resulting in a hung parliament after the snap election.The formation of the coalition
resulting from the 2010 election led to the Fixed-term Parliaments Act 2011, which instituted fixed five-year Parliaments and transferred the power to call
early elections from the Prime Minister to Parliament itself.
</item 6>

<item 7>
New Deal
By 1936, the term ``liberal ''typically was used for supporters of the New Deal and`` conservative'' for its opponents. From 1934 to 1938, Roosevelt was
assisted in his endeavors by a ``pro-spender ''majority in Congress (drawn from two - party, competitive, non-machine, progressive and left party districts). In
the 1938 midterm election, Roosevelt and his liberal supporters lost control of Congress to the bipartisan conservative coalition. Many historians distinguish
between a`` First New Deal'' (1933 -- 1934) and a ``Second New Deal ''(1935 -- 1938), with the second one more liberal and more controversial.
</item 7>

<item 8>
Declaration of war by the United States
The United States has formally declared war against foreign nations five separate times, each upon prior request by the President of the United States. Four of
those five declarations came after hostilities had begun. James Madison reported that in the Federal Convention of 1787, the phrase ``make war ''was changed
to`` declare war'' in order to leave to the Executive the power to repel sudden attacks but not to commence war without the explicit approval of Congress.
Debate continues as to the legal extent of the President's authority in this regard. Public opposition to American involvement in foreign wars, particularly
during the 1930s, was expressed as support for a Constitutional Amendment that would require a national referendum on a declaration of war. Several
Constitutional Amendments, such as the Ludlow Amendment, have been proposed that would require a national referendum on a declaration of war.
</item 8>

<item 9>
Powers of the United States Congress
In 1993, one writer noted ``Congress's war power has become the most flagrantly disregarded provision in the Constitution, ''and that the`` real erosion (of
Congressional authority to declare war) began after World War II.'' President George H.W. Bush claimed he could begin Operation Desert Storm and launch a
``deliberate, unhurried, post -- Cold War decision to start a war ''without Congressional approval. Critics charge that President George W. Bush largely
initiated the Iraq War with little debate in Congress or consultation with Congress, despite a Congressional vote on military force authorization. Disagreement
about the extent of congressional versus presidential power regarding war has been present periodically throughout the nation's history.
</item 9>

<item 10>
Canada
The direct participation of the monarch and the governor general in areas of governance is limited. In practice, their use of the executive powers is directed
by the Cabinet, a committee of ministers of the Crown responsible to the elected House of Commons of Canada and chosen and headed by the prime minister (at
present Justin Trudeau), the head of government. The governor general or monarch may, though, in certain crisis situations exercise their power without
ministerial advice. To ensure the stability of government, the governor general will usually appoint as prime minister the individual who is the current leader
of the political party that can obtain the confidence of a plurality in the House of Commons. The Prime Minister's Office (PMO) is thus one of the most powerful
institutions in government, initiating most legislation for parliamentary approval and selecting for appointment by the Crown, besides the aforementioned, the
governor general, lieutenant governors, senators, federal court judges, and heads of Crown corporations and government agencies. The leader of the party with
the second-most seats usually becomes the leader of Her Majesty's Loyal Opposition and is part of an adversarial parliamentary system intended to keep the
government in check.
</item 10>

<item 11>
United States presidential nominating convention
In 1831 the Anti-Masonic Party convened in Baltimore, Maryland to select a single presidential candidate agreeable to the whole party leadership in the 1832
presidential election. The National Republican and Democratic Parties soon followed suit.
</item 11>

<item 12>
Twelfth Amendment to the United States Constitution
The person having the greatest number of votes as Vice-President, shall be the Vice-President, if such number be a majority of the whole number of Electors
appointed, and if no person have a majority, then from the two highest numbers on the list, the Senate shall choose the Vice-President; a quorum for the purpose
shall consist of two - thirds of the whole number of Senators, and a majority of the whole number shall be necessary to a choice. But no person constitutionally
ineligible to the office of President shall be eligible to that of Vice-President of the United States.
</item 12>

<item 13>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 13>

<item 14>
Article One of the United States Constitution
Supreme Court has often reaffirmed Congress's exclusive hold on this power (e.g. Burns v. Wilson, 346 U.S. 137 (1953)). Congress used this power twice soon
after World War II with the enactment of two statutes: the Uniform Code of Military Justice to improve the quality and fairness of courts martial and military
justice, and the Federal Tort Claims Act which among other rights had allowed military service persons to sue for damages until the U.S. Supreme Court repealed
that section of the statute in a divisive series of cases, known collectively as the Feres Doctrine.
</item 14>

<item 15>
Affirmative action in the United States
On July 26, Truman mandated the end of hiring and employment discrimination in the federal government, reaffirming FDR's order of 1941.:40 He issued two
executive orders on July 26, 1948: Executive Order 9980 and Executive Order 9981. Executive Order 9980, named Regulations Governing for Employment Practices
within the Federal Establishment, instituted fair employment practices in the civilian agencies of the federal government. The order created the position of
Fair Employment Officer. The order "established in the Civil Service Commission a Fair Employment Board of not less than seven persons." Executive Order 9981,
named Establishing the President's Committee on Equality of Treatment and Opportunity in the Armed Services, called for the integration of the Armed Forces and
the creation of the National Military Establishment to carry out the executive order.
</item 15>

<item 16>
Powers of the United States Congress
The Constitution also gives Congress an important role in national defense, including the exclusive power to declare war, to raise and maintain the armed
forces, and to make rules for the military. Some critics charge that the executive branch has usurped Congress's Constitutionally - defined task of declaring
war. While historically presidents initiated the process for going to war, they asked for and received formal war declarations from Congress for the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I, and World War II, although President Theodore Roosevelt's military move into Panama
in 1903 did not get Congressional assent. Presidents have initiated war without Congressional war declarations; Truman called the Korean War a ``police action
''and the Vietnam War lasted over a decade without a declaration of war. In 1970, Time magazine noted:`` All told, it has been calculated, U.S. presidents have
ordered troops into position or action without a formal congressional declaration a total of 149 times'' before 1970.
</item 16>

<item 17>
John Kerry
In the State Department, Kerry quickly earned a reputation "for being aloof, keeping to himself, and not bothering to read staff memos." Career State Department
officials have complained that power has become too centralized under Kerry's leadership, which slows department operations when Kerry is on one of his frequent
overseas trips. Others in State describe Kerry as having "a kind of diplomatic attention deficit disorder" as he shifts from topic to topic instead of focusing
on long-term strategy. When asked whether he was traveling too much, he responded, "Hell no. I'm not slowing down." Despite Kerry's early achievements, morale
at State is lower than under Hillary Clinton according to department employees. However, after Kerry's first six months in the State Department, a Gallup poll
found he had high approval ratings among Americans as Secretary of State. After a year, another poll showed Kerry's favorability continued to rise. Less than
two years into Kerry's term, the Foreign Policy Magazine's 2014 Ivory Tower survey of international relations scholars asked, "Who was the most effective U.S.
Secretary of State in the past 50 years?"; John Kerry and Lawrence Eagleburger tied for 11th place out of the 15 confirmed Secretaries of State in that period.
</item 17>

<item 18>
Panama Canal Zone
Roosevelt was angered by the Colombians' actions, especially when the Colombian Senate made a counteroffer that was more financially advantageous to Colombia. A
Frenchman who had worked on his nation's canal efforts, Philippe Bunau - Varilla, represented Panamanian insurgents; he met with Roosevelt and with Secretary of
State John Hay, who saw to it that his principals received covert support. When the revolution came in November 1903, the United States intervened to protect
the rebels, who succeeded in taking over the province, declaring it independent as the Republic of Panama. Bunau - Varilla was initially the Panamanian
representative in the United States, though he was about to be displaced by actual Panamanians, and hastily negotiated a treaty, giving the United States a zone
20 miles (32 km) wide and full authority to pass laws to govern that zone. The Panama Canal Zone (Canal Zone, or Zone) excluded Panama City and Colón, but
included four offshore islands, and permitted the United States to add to the zone any additional lands needed to carry on canal operations.
</item 18>

<item 19>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 19>

<item 20>
Era of Good Feelings
The Era of Good Feelings marked a period in the political history of the United States that reflected a sense of national purpose and a desire for unity among
Americans in the aftermath of the War of 1812. The era saw the collapse of the Federalist Party and an end to the bitter partisan disputes between it and the
dominant Democratic - Republican Party during the First Party System. President James Monroe strove to downplay partisan affiliation in making his nominations,
with the ultimate goal of national unity and eliminating parties altogether from national politics. The period is so closely associated with Monroe's presidency
(1817 -- 1825) and his administrative goals that his name and the era are virtually synonymous.
</item 20>

<item 21>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 21>

<item 22>
Royal assent
In the United Kingdom, a bill is presented for royal assent after it has passed all the required stages in both the House of Commons and the House of Lords.
Under the Parliament Acts 1911 and 1949, the House of Commons may, under certain circumstances, direct that a bill be presented for assent despite lack of
passage by the House of Lords. Officially, assent is granted by the sovereign or by Lords Commissioners authorised to act by letters patent. It may be granted
in parliament or outside parliament; in the latter case, each house must be separately notified before the bill takes effect.
</item 22>

<item 23>
44th United States Congress
The Forty-fourth United States Congress was a meeting of the legislative branch of the United States federal government, consisting of the United States Senate
and the United States House of Representatives. It met in Washington, D.C. from March 4, 1875, to March 4, 1877, during the seventh and eighth years of Ulysses
S. Grant's presidency. The apportionment of seats in the House of Representatives was based on the Ninth Census of the United States in 1870. For the first time
since the American Civil War, the House had a Democratic majority. The Senate maintained a Republican majority.
</item 23>

<item 24>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 24>

<item 25>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 25>

<item 26>
Separation of powers under the United States Constitution
The president is the civilian Commander in Chief of the Army and Navy of the United States. He has the authority to command them to take appropriate military
action in the event of a sudden crisis. However, only the Congress is explicitly granted the power to declare war per se, as well as to raise, fund and maintain
the armed forces. Congress also has the duty and authority to prescribe the laws and regulations under which the armed forces operate, such as the Uniform Code
of Military Justice, and requires that all Generals and Admirals appointed by the president be confirmed by a majority vote of the Senate before they can assume
their office.
</item 26>

<item 27>
Separation of powers under the United States Constitution
Executive power is vested, with exceptions and qualifications, in the President. By law (Section 2.) the president becomes the Commander in Chief of the Army
and Navy, Militia of several states when called into service, has power to make treaties and appointments to office "with the Advice and Consent of the Senate,"
receive Ambassadors and Public Ministers, and "take care that the laws be faithfully executed" (Section 3.) By using these words, the Constitution does not
require the president to personally enforce the law; rather, officers subordinate to the president may perform such duties. The Constitution empowers the
president to ensure the faithful execution of the laws made by Congress and approved by the President. Congress may itself terminate such appointments, by
impeachment, and restrict the president. Bodies such as the War Claims Commission, the Interstate Commerce Commission and the Federal Trade Commission—all
quasi-judicial—often have direct Congressional oversight.
</item 27>

<item 28>
Speaker of the United States House of Representatives
The Speaker of the House is the presiding officer of the United States House of Representatives. The office was established in 1789 by Article I, Section 2 of
the United States Constitution. The Speaker is the political and parliamentary leader of the House of Representatives, and is simultaneously the House's
presiding officer, de facto leader of the body's majority party, and the institution's administrative head. Speakers also perform various other administrative
and procedural functions. Given these several roles and responsibilities, the Speaker usually does not personally preside over debates. That duty is instead
delegated to members of the House from the majority party. Neither does the Speaker regularly participate in floor debates nor vote.
</item 28>

<item 29>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 29>

<item 30>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 30>

<item 31>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 31>

<item 32>
Political party
At the same time, the political party reached its modern form, with a membership disciplined through the use of a party whip and the implementation of efficient
structures of control. The Home Rule League Party, campaigning for Home Rule for Ireland in the British Parliament was fundamentally changed by the great Irish
political leader Charles Stewart Parnell in the 1880s. In 1882, he changed his party's name to the Irish Parliamentary Party and created a well-organized grass
roots structure, introducing membership to replace "ad hoc" informal groupings. He created a new selection procedure to ensure the professional selection of
party candidates committed to taking their seats, and in 1884 he imposed a firm 'party pledge' which obliged MPs to vote as a bloc in parliament on all
occasions. The creation of a strict party whip and a formal party structure was unique at the time. His party's efficient structure and control contrasted with
the loose rules and flexible informality found in the main British parties; – they soon came to model themselves on the Parnellite model.
</item 32>

<item 33>
John Kerry
In his 2004 presidential campaign, Kerry criticized George W. Bush for the Iraq War. He and his running mate, North Carolina Senator John Edwards, lost the
election, finishing 35 electoral votes behind Bush and Vice President Dick Cheney. Kerry returned to the Senate, becoming Chairman of the Senate Committee on
Small Business and Entrepreneurship in 2007 and then of the Foreign Relations Committee in 2009. In January 2013, Kerry was nominated by President Barack Obama
to succeed outgoing Secretary of State Hillary Clinton and then confirmed by the U.S. Senate, assuming the office on February 1, 2013.
</item 33>

<item 34>
North Carolina
In 2012, the state elected a Republican Governor (Pat McCrory) and Lieutenant Governor (Dan Forest) for the first time in more than two decades, while also
giving the Republicans veto-proof majorities in both the State House of Representatives and the State Senate. Several U.S. House of Representatives seats also
flipped control, with the Republicans holding nine seats to the Democrats' four. In the 2014 mid-term elections, Republican David Rouzer won the state's Seventh
Congressional District seat, increasing the congressional delegation party split to 10-3 in favor of the GOP.
</item 34>

<item 35>
Tanzania
The U.S. Senate passed a reform bill in May 2010, following the House which passed a bill in December 2009. These bills must now be reconciled. The New York
Times provided a comparative summary of the features of the two bills, which address to varying extent the principles enumerated by the Obama administration.
For instance, the Volcker Rule against proprietary trading is not part of the legislation, though in the Senate bill regulators have the discretion but not the
obligation to prohibit these trades.
</item 35>

<item 36>
United States House of Representatives
The composition of the House is established by Article One of the United States Constitution. The House is composed of Representatives who sit in congressional
districts that are allocated to each of the 50 states on a basis of population as measured by the U.S. Census, with each district entitled to one
representative. Since its inception in 1789, all Representatives have been directly elected. The total number of voting representatives is fixed by law at 435.
As of the 2010 Census, the largest delegation is that of California, with fifty - three representatives. Seven states have the smallest delegation possible, a
single representative: Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
</item 36>

<item 37>
Labour Party (UK)
The Communist Party of Great Britain was refused affiliation to the Labour Party between 1921 and 1923. Meanwhile, the Liberal Party declined rapidly, and the
party also suffered a catastrophic split which allowed the Labour Party to gain much of the Liberals' support. With the Liberals thus in disarray, Labour won
142 seats in 1922, making it the second largest political group in the House of Commons and the official opposition to the Conservative government. After the
election the now-rehabilitated Ramsay MacDonald was voted the first official leader of the Labour Party.
</item 37>

<item 38>
2010 United States House of Representatives elections
Notable freshmen included future Senators Cory Gardner, Todd Young, James Lankford, and Tim Scott, future Governor of Delaware John Carney, future Director of
the Office of Management and Budget Mick Mulvaney, future Secretary of State Mike Pompeo, future Lieutenant Governor of Arkansas Tim Griffin, and future
Louisiana Attorney General Jeff Landry.
</item 38>

<item 39>
Cabinet of Franjo Gregurić
The Third Government of the Republic of Croatia () or The Government of National Unity (Croatian: "Vlada nacionalnog jedinstva") was the Croatian Government
cabinet led by Prime Minister Franjo Gregurić. It was announced on 17 July 1991 in response to the escalation of the Croatian War of Independence. It was the
3rd cabinet of Croatia since the first multi-party elections, and its term ended on 12 August 1992 after the first parliamentary election under the 1990
Croatian Constitution. During the term of this cabinet Croatia gained internationally diplomatic recognition and became a member of the United Nations.
</item 39>

<item 40>
Dwight D. Eisenhower
Whittaker was unsuited for the role and soon retired. Stewart and Harlan were conservative Republicans, while Brennan was a Democrat who became a leading voice
for liberalism. In selecting a Chief Justice, Eisenhower looked for an experienced jurist who could appeal to liberals in the party as well as law-and-order
conservatives, noting privately that Warren "represents the kind of political, economic, and social thinking that I believe we need on the Supreme Court ... He
has a national name for integrity, uprightness, and courage that, again, I believe we need on the Court". In the next few years Warren led the Court in a series
of liberal decisions that revolutionized the role of the Court.
</item 40>

<item 41>
115th United States Congress
The One Hundred Fifteenth United States Congress is the current meeting of the legislative branch of the United States federal government, composed of the
Senate and the House of Representatives. It meets in Washington, D.C. from January 3, 2017, to January 3, 2019, during the final weeks of the Obama presidency
and the first two years of Donald Trump's presidency. The November 2016 elections maintained Republican control of both the House and Senate.
</item 41>

<item 42>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 42>

<item 43>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 43>

<item 44>
111th United States Congress
The One Hundred Eleventh United States Congress was a meeting of the legislative branch of the United States federal government from January 3, 2009, until
January 3, 2011. It began during the last two weeks of the George W. Bush administration, with the remainder spanning the first two years of Barack Obama's
presidency. It was composed of the Senate and the House of Representatives. The apportionment of seats in the House was based on the 2000 U.S. Census. In the
November 4, 2008, elections, the Democratic Party increased its majorities in both chambers, giving President Obama a Democratic majority in the legislature for
the first two years of his presidency. A new delegate seat was created for the Northern Mariana Islands. The 111th Congress had the most experienced members in
history: at the start of the 111th Congress, the average member of the House had served 10.3 years, while the average Senator had served 13.4 years. This
Congress has been considered one of the most productive Congresses in history in terms of legislation passed since the 89th Congress, during Lyndon B. Johnson's
Great Society.
</item 44>

<item 45>
United States Coast Guard
On 25 November 2002, the Homeland Security Act was signed into law by U.S. President George W. Bush, designating the Coast Guard to be placed under the U.S.
Department of Homeland Security. The transfer of administrative control from the U.S. Department of Transportation to the U.S. Department of Homeland Security
was completed the following year, on 1 March 2003.
</item 45>

<item 46>
Estonia
The Prime Minister has the right to appoint a maximum of three such ministers, as the limit of ministers in one government is fifteen. It is also known as the
cabinet. The cabinet carries out the country's domestic and foreign policy, shaped by parliament; it directs and co-ordinates the work of government
institutions and bears full responsibility for everything occurring within the authority of executive power. The government, headed by the Prime Minister, thus
represents the political leadership of the country and makes decisions in the name of the whole executive power.
</item 46>

<item 47>
Korvald's Cabinet
Korvald's Cabinet governed Norway between 18 October 1972 and 16 October 1973. The center cabinet led by Lars Korvald and consisted of the Christian Democratic
Party, the Centre Party and the Liberal Party.
</item 47>

<item 48>
History of Australia
Politically, Robert Menzies and the Liberal Party of Australia dominated much of the immediate post war era, defeating the Labor government of Ben Chifley in
1949, in part over a Labor proposal to nationalise banks and following a crippling coal strike led by the Australian Communist Party. Menzies became the
country's longest-serving Prime Minister and the Liberal party, in coalition with the rural based Country Party, won every federal election until 1972.
</item 48>

<item 49>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 49>

<item 50>
Great power
The victorious great powers also gained an acknowledgement of their status through permanent seats at the League of Nations Council, where they acted as a type
of executive body directing the Assembly of the League. However, the Council began with only four permanent members—the United Kingdom, France, Italy, and
Japan—because the United States, meant to be the fifth permanent member, left because the US Senate voted on 19 March 1920 against the ratification of the
Treaty of Versailles, thus preventing American participation in the League.
</item 50>

<item 51>
Founding Fathers of the United States
The newly founded country of the United States had to create a new government to replace the British Parliament. The U.S. adopted the Articles of Confederation,
a declaration that established a national government with a one - house legislature. Its ratification by all thirteen colonies gave the second Congress a new
name: the Congress of the Confederation, which met from 1781 to 1789. The Constitutional Convention took place during the summer of 1787, in Philadelphia.
Although the Convention was called to revise the Articles of Confederation, the intention from the outset for some including James Madison and Alexander
Hamilton was to create a new frame of government rather than amending the existing one. The delegates elected George Washington to preside over the Convention.
The result of the Convention was the United States Constitution and the replacement of the Continental Congress with the United States Congress.
</item 51>

<item 52>
Party leaders of the United States Senate
The Senate Majority and Minority Leaders are two United States Senators and members of the party leadership of the United States Senate. These leaders serve as
the chief Senate spokespeople for the political parties respectively holding the majority and the minority in the United States Senate, and manage and schedule
the legislative and executive business of the Senate. They are elected to their positions in the Senate by their respective party caucuses, the Senate
Democratic Caucus and the Senate Republican Conference.
</item 52>

<item 53>
Tyranny of the majority
Tyranny of the majority (or tyranny of the masses) refers to an inherent weakness of majority rule in which the majority of an electorate can and does place its
own interests above, and at the expense of, those in the minority. This results in oppression of minority groups comparable to that of a tyrant or despot,
argued John Stuart Mill in his famous 1859 book On Liberty.
</item 53>

<item 54>
Twenty-fifth Amendment to the United States Constitution
On July 21, 2007, President Bush again invoked Section 3 in response to having to undergo a colonoscopy, temporarily transferring his powers to Vice President
Cheney. President Bush invoked Section 3 at 7: 16 a.m. EDT. He reclaimed his powers at 9: 21 a.m. EDT. As happened in 2002, Bush specifically cited Section 3
when he transferred the Presidential powers to the Vice President and when he reclaimed those powers.
</item 54>

<item 55>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 55>

<item 56>
African-American candidates for President of the United States
Major party, African American candidates for President of the United States could not run in primaries until nearly the third quarter of the 20th century, after
the passage of the Civil Rights Act (1964) and Voting Rights Act (1965) opened up political participation to blacks in the South. Also, party changes to give
more weight to candidates' performance in primaries, rather than to party leaders' negotiation in secret, opened up the fields. In 2008, Senator Barack Obama
was elected the 44th president of the United States, the first African American to win the office.
</item 56>

<item 57>
Two-party system
A two - party system is a party system where two major political parties dominate the government. One of the two parties typically holds a majority in the
legislature and is usually referred to as the majority or governing party while the other is the minority or opposition party. Around the world, the term has
different senses. For example, in the United States, Jamaica, and Malta, the sense of two party system describes an arrangement in which all or nearly all
elected officials belong to one of the only two major parties, and third parties rarely win any seats in the legislature. In such arrangements, two - party
systems are thought to result from various factors like winner takes all election rules. In such systems, while chances for third party candidates winning
election to major national office are remote, it is possible for groups within the larger parties, or in opposition to one or both of them, to exert influence
on the two major parties.
</item 57>

<item 58>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 58>

<item 59>
Texas House of Representatives
The Speaker of the House is the presiding officer and highest - ranking member of the House. The Speaker's duties include maintaining order within the House,
recognizing members during debate, ruling on procedural matters, appointing members to the various committees and sending bills for committee review. The
Speaker pro tempore is primarily a ceremonial position, but does, by long - standing tradition, preside over the House during its consideration of local and
consent bills.
</item 59>

<item 60>
United States Department of the Navy
The United States Department of the Navy (DoN) was established by an Act of Congress on April 30, 1798 (initiated by the recommendation of James McHenry), to
provide a government organizational structure to the United States Navy, the United States Marine Corps (from 1834 onward) and, when directed by the President
(or Congress during time of war), the United States Coast Guard, as a service within the Navy, though each remain independent service branches. The Department
of the Navy was an Executive Department and the Secretary of the Navy was a member of the President's cabinet until 1949, when amendments to the National
Security Act of 1947 changed the name of the National Military Establishment to the Department of Defense and made it an Executive Department. The Department of
the Navy then became, along with the Department of the Army and Department of the Air Force, a Military Department within the Department of Defense: subject to
the authority, direction and control of the Secretary of Defense.
</item 60>

<item 61>
North American Free Trade Agreement
The earlier Canada -- United States Free Trade Agreement had been controversial and divisive in Canada, and the 1988 Canadian election involved discussion on
the issue. In that election, more Canadians voted for anti-free trade parties (the Liberals and the New Democrats) but the split caused more seats in parliament
to be won by the pro-free trade Progressive Conservatives (PCs). Mulroney and the PCs had a parliamentary majority and were easily able to pass the 1987 Canada
- U.S. FTA and NAFTA bills. However, he was replaced as Conservative leader and prime minister by Kim Campbell. Campbell led the PC party into the 1993 election
where they were decimated by the Liberal Party under Jean Chrétien, who had campaigned on a promise to renegotiate or abrogate NAFTA; however, Chrétien
subsequently negotiated two supplemental agreements with the new U.S. president. In the U.S., Bush, who had worked to ``fast track ''the signing prior to the
end of his term, ran out of time and had to pass the required ratification and signing of the implementation law to incoming president Bill Clinton.
</item 61>

<item 62>
Indian National Congress
From 2004 to 2014, the Congress - led United Progressive Alliance, a coalition of several regional parties, formed the Indian government, and was headed by
Prime Minister Manmohan Singh. The leader of the party during the period, Sonia Gandhi has served the longest term as the president of the party. As of March
2018, the party is in power in three states: Punjab, Karnataka and Mizoram and the union territory of Puducherry.
</item 62>

<item 63>
Party leaders of the United States House of Representatives
The style and role of any minority leader is influenced by a variety of elements, including personality and contextual factors, such as the size and cohesion of
the minority party, whether his or her party controls the White House, the general political climate in the House, and the controversy that is sometimes
associated with the legislative agenda. Despite the variability of these factors, there are a number of institutional obligations associated with this position.
Many of these assignments or roles are spelled out in the House rule book. Others have devolved upon the position in other ways. To be sure, the minority leader
is provided with extra staff resources—beyond those accorded him or her as a Representative—to assist in carrying out diverse leadership functions. Worth
emphasis is that there are limits on the institutional role of the minority leader, because the majority party exercises disproportionate influence over the
agenda, partisan ratios on committees, staff resources, administrative operations, and the day-to-day schedule and management of floor activities.
</item 63>

<item 64>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 64>

<item 65>
Queen Victoria
In 1839, Melbourne resigned after Radicals and Tories (both of whom Victoria detested) voted against a bill to suspend the constitution of Jamaica. The bill
removed political power from plantation owners who were resisting measures associated with the abolition of slavery. The Queen commissioned a Tory, Sir Robert
Peel, to form a new ministry. At the time, it was customary for the prime minister to appoint members of the Royal Household, who were usually his political
allies and their spouses. Many of the Queen's ladies of the bedchamber were wives of Whigs, and Peel expected to replace them with wives of Tories. In what
became known as the bedchamber crisis, Victoria, advised by Melbourne, objected to their removal. Peel refused to govern under the restrictions imposed by the
Queen, and consequently resigned his commission, allowing Melbourne to return to office.
</item 65>

<item 66>
Royal assent
The government, consisting of the monarch and the ministers, will then usually approve the proposal and the sovereign and one of the ministers signs the
proposal with the addition of an enacting clause, thereafter notifying the States General that "The King assents to the proposal." It has happened in
exceptional circumstances that the government does not approve a law that has been passed in parliament. In such a case, neither the monarch nor a minister will
sign the bill, notifying the States General that "The King will keep the proposal under advisement." A law that has received royal assent will be published in
the State Magazine, with the original being kept in the archives of the King's Offices.
</item 66>

<item 67>
Tammany Hall
Tammany Hall, also known as the Society of St. Tammany, the Sons of St. Tammany, or the Columbian Order, was a New York City political organization founded in
1786 and incorporated on May 12, 1789, as the Tammany Society. It was the Democratic Party political machine that played a major role in controlling New York
City and New York State politics and helping immigrants, most notably the Irish, rise up in American politics from the 1790s to the 1960s. It typically
controlled Democratic Party nominations and political patronage in Manhattan from the mayoral victory of Fernando Wood in 1854 and used its patronage resources
to build a loyal, well - rewarded core of district and precinct leaders; after 1850 the great majority were Irish Catholics.
</item 67>

<item 68>
Vance C. McCormick
Vance Criswell McCormick (June 19, 1872 – June 16, 1946) was an American politician and prominent businessman from Harrisburg, Pennsylvania. He served as mayor
of Harrisburg from 1902 to 1905 and as United States Democratic National Committee chairman from 1916 to 1919. He was appointed chair of the American delegation
at the Treaty of Versailles in 1919, under President Woodrow Wilson.
</item 68>

<item 69>
1886 United States House of Representatives elections
Elections to the United States House of Representatives were held in 1886 for Representatives to the 50th Congress, taking place in the middle of President
Grover Cleveland's first term.
</item 69>

<item 70>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 70>

<item 71>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 71>

<item 72>
Appropriation bill
According to the Origination Clause of the United States Constitution, all bills for raising revenue, generally tax bills, must originate in the House of
Representatives, similar to the Westminster system requirement that all money bills originate in the lower house. Traditionally, though, appropriation bills
also originate in the House of Representatives. House appropriations bills begin with ``H.R. '', meaning`` House of Representatives''. In reference to revenue
bills, the Constitution also states that the ``Senate may propose or concur with Amendments as on other Bills. ''As with revenue bills, the Senate and House
each drafts and considers its own appropriation bill. The Senate then`` cuts - and - pastes,'' substituting the language of its version of a particular
appropriation bill for the language of the House bill, then agrees to the bill as amended.
</item 72>

<item 73>
Parliament
In the United Kingdom, Parliament consists of the House of Commons, the House of Lords, and the Monarch. The House of Commons is composed of 650 (soon to be
600) members who are directly elected by British citizens to represent single - member constituencies. The leader of a Party that wins more than half the seats,
or less than half but is able to gain the support of smaller parties to achieve a majority in the house is invited by the Monarch to form a government. The
House of Lords is a body of long - serving, unelected members: Lords Temporal - 92 of whom inherit their titles (and of whom 90 are elected internally by
members of the House to lifetime seats), 588 of whom have been appointed to lifetime seats, and Lords Spiritual - 26 bishops, who are part of the house while
they remain in office.
</item 73>

<item 74>
Liberal Party of Australia
The UAP had been formed as a new conservative alliance in 1931, with Labor defector Joseph Lyons as its leader. The stance of Lyons and other Labor rebels
against the more radical proposals of the Labor movement to deal the Great Depression had attracted the support of prominent Australian conservatives. With
Australia still suffering the effects of the Great Depression, the newly formed party won a landslide victory at the 1931 Election, and the Lyons Government
went on to win three consecutive elections. It largely avoided Keynesian pump-priming and pursued a more conservative fiscal policy of debt reduction and
balanced budgets as a means of stewarding Australia out of the Depression. Lyons' death in 1939 saw Robert Menzies assume the Prime Ministership on the eve of
war. Menzies served as Prime Minister from 1939 to 1941 but resigned as leader of the minority World War II government amidst an unworkable parliamentary
majority. The UAP, led by Billy Hughes, disintegrated after suffering a heavy defeat in the 1943 election.
</item 74>

<item 75>
Dwight D. Eisenhower
As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses,
Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP.
Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive
Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect
progressivism or I won't be with them anymore."
</item 75>

<item 76>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 76>

<item 77>
United States Congress
The Congress meets in the United States Capitol in Washington, D.C. Both senators and representatives are chosen through direct election, though vacancies in
the Senate may be filled by a gubernatorial appointment. Congress has 535 voting members: 435 Representatives and 100 Senators. The House of Representatives has
six non-voting members representing Puerto Rico, American Samoa, Guam, the Northern Mariana Islands, the U.S. Virgin Islands, and Washington, D.C. in addition
to its 435 voting members. Although they can not vote, these members can sit on congressional committees and introduce legislation.
</item 77>

<item 78>
2017 Speaker of the United States House of Representatives election
An election for the Speaker of the U.S. House of Representatives took place on January 3, 2017, during the opening day of the 115th United States Congress. The
incumbent speaker, Paul Ryan, was re-elected. The election took place following the Republican Party's victory in the United States House of Representatives
elections, 2016.
</item 78>

<item 79>
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 79>

<item 80>
History of the Liberal Party of Canada
The Liberals are descended from the mid-19th century Reformers who agitated for responsible government throughout British North America. These included George
Brown, Robert Baldwin, William Lyon Mackenzie and the Clear Grits in Upper Canada, Joseph Howe in Nova Scotia, and the Patriotes and Rouges in Lower Canada led
by figures such as Louis - Joseph Papineau. The Clear Grits and Parti rouge sometimes functioned as a united bloc in the legislature of the Province of Canada
beginning in 1854, and a united Liberal Party combining both English and French Canadian members was formed in 1861.
</item 80>

<item 81>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 81>

<item 82>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 82>

<item 83>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 83>

<item 84>
Article One of the United States Constitution
Congress has several powers related to war and the armed forces. Under the War Powers Clause, only Congress may declare war, but in several cases it has,
without declaring war, granted the President the authority to engage in military conflicts. Five wars have been declared in United States' history: the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I and World War II. Some historians argue that the legal doctrines and legislation
passed during the operations against Pancho Villa constitute a sixth declaration of war. Congress may grant letters of marque and reprisal. Congress may
establish and support the armed forces, but no appropriation made for the support of the army may be used for more than two years. This provision was inserted
because the Framers feared the establishment of a standing army, beyond civilian control, during peacetime. Congress may regulate or call forth the state
militias, but the states retain the authority to appoint officers and train personnel. Congress also has exclusive power to make rules and regulations governing
the land and naval forces. Although the executive branch and the Pentagon have asserted an ever - increasing measure of involvement in this process, the U.S.
</item 84>

<item 85>
Minority governments in Canada
In Canada's parliamentary system of responsible government, minority governments occur when no party has a majority of seats in the legislature. Typically, but
not necessarily, the party with a plurality of seats forms the government. In a minority situation, governments must rely on the support of other parties to
stay in power, providing less stability than a majority government. In Canada, political parties rarely form official coalition governments to form a majority.
</item 85>

<item 86>
United States Army
The army is led by a civilian Secretary of the Army, who has the statutory authority to conduct all the affairs of the army under the authority, direction and
control of the Secretary of Defense. The Chief of Staff of the Army, who is the highest-ranked military officer in the army, serves as the principal military
adviser and executive agent for the Secretary of the Army, i.e., its service chief; and as a member of the Joint Chiefs of Staff, a body composed of the service
chiefs from each of the four military services belonging to the Department of Defense who advise the President of the United States, the Secretary of Defense,
and the National Security Council on operational military matters, under the guidance of the Chairman and Vice Chairman of the Joint Chiefs of Staff. In 1986,
the Goldwater–Nichols Act mandated that operational control of the services follows a chain of command from the President to the Secretary of Defense directly
to the unified combatant commanders, who have control of all armed forces units in their geographic or function area of responsibility. Thus, the secretaries of
the military departments (and their respective service chiefs underneath them) only have the responsibility to organize, train and equip their service
components.
</item 86>

<item 87>
Scottish Parliament
The party, or parties, that hold the majority of seats in the Parliament forms the Scottish Government. In contrast to many other parliamentary systems,
Parliament elects a First Minister from a number of candidates at the beginning of each parliamentary term (after a general election). Any member can put their
name forward to be First Minister, and a vote is taken by all members of Parliament. Normally, the leader of the largest party is returned as First Minister,
and head of the Scottish Government. Theoretically, Parliament also elects the Scottish Ministers who form the government of Scotland and sit in the Scottish
cabinet, but such ministers are, in practice, appointed to their roles by the First Minister. Junior ministers, who do not attend cabinet, are also appointed to
assist Scottish ministers in their departments. Most ministers and their juniors are drawn from amongst the elected MSPs, with the exception of Scotland's Chief
Law Officers: the Lord Advocate and the Solicitor General. Whilst the First Minister chooses the ministers – and may decide to remove them at any time – the
formal appointment or dismissal is made by the Sovereign.
</item 87>

<item 88>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 88>

<item 89>
First Rutte cabinet
The First Rutte cabinet, also called the Rutte–Verhagen cabinet was the cabinet of the Netherlands from 14 October 2010 until 5 November 2012. The cabinet was
formed by the political parties People's Party for Freedom and Democracy (VVD) and the Christian Democratic Appeal (CDA) after the election of 2010. The
right-wing cabinet was a minority government in the House of Representatives but was supported by the Party for Freedom (PVV) for a majority. It was the first
of three cabinets of Mark Rutte, the Leader of the People's Party for Freedom and Democracy as Prime Minister, with Maxime Verhagen the Leader of the Christian
Democratic Appeal serving as Deputy Prime Minister.
</item 89>

<item 90>
History of United States debt ceiling
The history of United States debt ceiling deals with movements in the United States debt ceiling since it was created in 1917. Management of the United States
public debt is an important part of the macroeconomics of the United States economy and finance system, and the debt ceiling is a limitation on the federal
government's ability to manage the economy and finance system. The debt ceiling is also a limitation on the federal government's ability to finance government
operations, and the failure of Congress to authorise an increase in the debt ceiling has resulted in crises, especially in recent years. The debt ceiling has
been suspended since October 30, 2015.
</item 90>

<item 91>
Montana
However, at the state level, the pattern of split ticket voting and divided government holds. Democrats currently hold one of the state's U.S. Senate seats, as
well as four of the five statewide offices (Governor, Superintendent of Public Instruction, Secretary of State and State Auditor). The lone congressional
district has been Republican since 1996 and in 2014 Steve Daines won one of the state's Senate seats for the GOP. The Legislative branch had split party control
between the house and senate most years between 2004 and 2010, when the mid-term elections returned both branches to Republican control. The state Senate is, as
of 2015, controlled by the Republicans 29 to 21, and the State House of Representatives at 59 to 41.
</item 91>

<item 92>
Democratic Party of Oregon
The Democratic Party of Oregon, based in Portland, is the official Oregon affiliate of the United States Democratic Party. It is recognized by the state of
Oregon as a major political party, along with the Oregon Republican Party. The State Central Committee, made up of two delegates elected from each of Oregon's
36 counties and one additional delegate for every 15,000 registered Democrats, is the main authoritative body of the party. After Oregon was admitted into the
Union in 1859, the Democratic party controlled the state. Oregon elected twice as many Democrats as Republicans between 1859 and 1879 in statewide elections for
governor, secretary of state, state treasurer, and congressmen. The party holds 38 members in the State House that has 60 representatives total, and 18 members
in the State Senate, out of 30 delegates total. The party also holds the Governor's office (Kate Brown), Attorney General (Ellen Rosenblum), Labor Commissioner
(Val Hoyle), and State Treasurer (Tobias Read). The Democrats also have both U.S senate positions in their state and send four of the five U.S House
representatives from Oregon to D.C.
</item 92>

<item 93>
Conservative Party (UK)
The Conservative Party, officially the Conservative and Unionist Party, is a centre - right political party in the United Kingdom. It is currently the governing
party, having been so since the 2010 general election, where a coalition government with the Liberal Democrats was formed. In 2015, the Conservatives led by
David Cameron won a surprise majority and formed the first Conservative majority government since 1992. However, the 2017 snap election on Thursday 8 June
resulted in a hung parliament, and the Conservatives lost their parliamentary majority. They are reliant on the support of a Northern Irish political party, the
Democratic Unionist Party (DUP), in order to command a majority in the House of Commons through a confidence - and - supply deal. The party leader, Theresa May,
has served as both Leader of the Conservative Party and Prime Minister since 13 July 2016. It is the largest party in local government with 9,237 councillors.
The Conservative Party is one of the two major contemporary political parties in the United Kingdom, the other being its modern rival, the Labour Party.
</item 93>

<item 94>
African Americans in the United States Congress
As a result of these measures, blacks acquired the right to vote across the Southern states. In several states (notably Mississippi and South Carolina), blacks
were the majority of the population. By forming coalitions with pro-Union whites, Republicans took control of the state legislatures. At the time, state
legislatures elected the members of the US Senate. During Reconstruction, only the state legislature of Mississippi elected any black senators. On February 25,
1870, Hiram Rhodes Revels was seated as the first black member of the Senate, while Blanche Bruce, also of Mississippi, seated in 1875, was the second. Revels
was the first black member of the Congress overall.
</item 94>

<item 95>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 95>

<item 96>
Politics of Japan
Several political parties exist in Japan, however, the politics of Japan have primarily been dominated by the LDP since 1955, with the DPJ playing an important
role as opposition several times. LDP was a ruling party during decades since 1955. Despite of existence of multiple parties, other parties were completely
ignored. Most of the prime ministers were elected from inner factions of LDP.
</item 96>

<item 97>
House of Commons of Canada
House of Commons of Canada Chambre des communes du Canada 42nd Parliament Type Type Lower House of the Parliament of Canada Leadership Speaker Geoff Regan,
Liberal Since December 3, 2015 Prime Minister Justin Trudeau, Liberal Since November 4, 2015 Leader of the Official Opposition Andrew Scheer, Conservative Since
May 27, 2017 Leader of the Government in the House of Commons Bardish Chagger, Liberal Since August 19, 2016 Opposition House Leader Candice Bergen,
Conservative Since September 15, 2016 Structure Seats 338 Political groups HM Government Liberal Party (183) HM Loyal Opposition Conservative Party (97) Other
Parties New Democratic Party (44) Bloc Québécois (10) Green Party (1) Independent (2) Vacant (1) Salary C $172,700 (sessional indemnity effective April 1, 2017)
Elections Voting system First - past - the - post Last election October 19, 2015 Next election Scheduled for October 21, 2019 Meeting place Centre Block --
Parliament Hill Ottawa Website www.ourcommons.ca
</item 97>

<item 98>
1936 United States presidential election
Roosevelt won in a landslide, carrying 46 of the 48 states and bringing in many additional Democratic members of Congress. After Lyndon B. Johnson's 61.1
percent share of the popular vote in 1964, Roosevelt's 60.8 percent is the second - largest percentage in U.S. history since the nearly unopposed election of
James Monroe in 1820, and his 98.5% of the electoral vote is the highest in two - party competition. Roosevelt won the largest number of electoral votes ever
recorded at that time, so far only surpassed by Ronald Reagan in 1984, when seven more electoral votes were available to contest. Garner won the highest
percentage of the electoral vote of any vice president. Landon became the second official major - party candidate since the current system was established to
win fewer than ten electoral votes by tying William Howard Taft, who won eight votes in his unsuccessful re-election campaign in 1912. No major - party
candidate has won so few electoral votes since this election. The closest anyone has come was Reagan's 1984 opponent Walter Mondale, who won only thirteen
electoral votes.
</item 98>

<item 99>
Affordable Health Care for America Act
The Affordable Health Care for America Act (or HR 3962) was a bill that was crafted by the United States House of Representatives in October 29th of 2009. It
never became law as originally drafted. At the encouragement of the Obama administration, the 111th Congress devoted much of its time to enacting reform of the
United States' health care system. Known as the ``House bill '', HR 3962 was the House of Representatives' chief legislative proposal during the health reform
debate.
</item 99>

<item 100>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 100>
=== END ITEM id=4909d1d2c6c8cd25 ===
