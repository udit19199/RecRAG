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

=== ITEM id=0316d716cfdf24c1 ===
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
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 1>

<item 2>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 2>

<item 3>
Tammany Hall
Tammany Hall, also known as the Society of St. Tammany, the Sons of St. Tammany, or the Columbian Order, was a New York City political organization founded in
1786 and incorporated on May 12, 1789, as the Tammany Society. It was the Democratic Party political machine that played a major role in controlling New York
City and New York State politics and helping immigrants, most notably the Irish, rise up in American politics from the 1790s to the 1960s. It typically
controlled Democratic Party nominations and political patronage in Manhattan from the mayoral victory of Fernando Wood in 1854 and used its patronage resources
to build a loyal, well - rewarded core of district and precinct leaders; after 1850 the great majority were Irish Catholics.
</item 3>

<item 4>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 4>

<item 5>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 5>

<item 6>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 6>

<item 7>
Separation of powers under the United States Constitution
Executive power is vested, with exceptions and qualifications, in the President. By law (Section 2.) the president becomes the Commander in Chief of the Army
and Navy, Militia of several states when called into service, has power to make treaties and appointments to office "with the Advice and Consent of the Senate,"
receive Ambassadors and Public Ministers, and "take care that the laws be faithfully executed" (Section 3.) By using these words, the Constitution does not
require the president to personally enforce the law; rather, officers subordinate to the president may perform such duties. The Constitution empowers the
president to ensure the faithful execution of the laws made by Congress and approved by the President. Congress may itself terminate such appointments, by
impeachment, and restrict the president. Bodies such as the War Claims Commission, the Interstate Commerce Commission and the Federal Trade Commission—all
quasi-judicial—often have direct Congressional oversight.
</item 7>

<item 8>
Affordable Health Care for America Act
The Affordable Health Care for America Act (or HR 3962) was a bill that was crafted by the United States House of Representatives in October 29th of 2009. It
never became law as originally drafted. At the encouragement of the Obama administration, the 111th Congress devoted much of its time to enacting reform of the
United States' health care system. Known as the ``House bill '', HR 3962 was the House of Representatives' chief legislative proposal during the health reform
debate.
</item 8>

<item 9>
Dwight D. Eisenhower
Whittaker was unsuited for the role and soon retired. Stewart and Harlan were conservative Republicans, while Brennan was a Democrat who became a leading voice
for liberalism. In selecting a Chief Justice, Eisenhower looked for an experienced jurist who could appeal to liberals in the party as well as law-and-order
conservatives, noting privately that Warren "represents the kind of political, economic, and social thinking that I believe we need on the Supreme Court ... He
has a national name for integrity, uprightness, and courage that, again, I believe we need on the Court". In the next few years Warren led the Court in a series
of liberal decisions that revolutionized the role of the Court.
</item 9>

<item 10>
Era of Good Feelings
The Era of Good Feelings marked a period in the political history of the United States that reflected a sense of national purpose and a desire for unity among
Americans in the aftermath of the War of 1812. The era saw the collapse of the Federalist Party and an end to the bitter partisan disputes between it and the
dominant Democratic - Republican Party during the First Party System. President James Monroe strove to downplay partisan affiliation in making his nominations,
with the ultimate goal of national unity and eliminating parties altogether from national politics. The period is so closely associated with Monroe's presidency
(1817 -- 1825) and his administrative goals that his name and the era are virtually synonymous.
</item 10>

<item 11>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 11>

<item 12>
Political party
The UK political system, while technically a multi-party system, has functioned generally as a two-party (sometimes called a "two-and-a-half party") system;
since the 1920s the two largest political parties have been the Conservative Party and the Labour Party. Before the Labour Party rose in British politics the
Liberal Party was the other major political party along with the Conservatives. Though coalition and minority governments have been an occasional feature of
parliamentary politics, the first-past-the-post electoral system used for general elections tends to maintain the dominance of these two parties, though each
has in the past century relied upon a third party to deliver a working majority in Parliament. (A plurality voting system usually leads to a two-party system, a
relationship described by Maurice Duverger and known as Duverger's Law.) There are also numerous other parties that hold or have held a number of seats in
Parliament.
</item 12>

<item 13>
111th United States Congress
The One Hundred Eleventh United States Congress was a meeting of the legislative branch of the United States federal government from January 3, 2009, until
January 3, 2011. It began during the last two weeks of the George W. Bush administration, with the remainder spanning the first two years of Barack Obama's
presidency. It was composed of the Senate and the House of Representatives. The apportionment of seats in the House was based on the 2000 U.S. Census. In the
November 4, 2008, elections, the Democratic Party increased its majorities in both chambers, giving President Obama a Democratic majority in the legislature for
the first two years of his presidency. A new delegate seat was created for the Northern Mariana Islands. The 111th Congress had the most experienced members in
history: at the start of the 111th Congress, the average member of the House had served 10.3 years, while the average Senator had served 13.4 years. This
Congress has been considered one of the most productive Congresses in history in terms of legislation passed since the 89th Congress, during Lyndon B. Johnson's
Great Society.
</item 13>

<item 14>
United States Department of the Navy
The United States Department of the Navy (DoN) was established by an Act of Congress on April 30, 1798 (initiated by the recommendation of James McHenry), to
provide a government organizational structure to the United States Navy, the United States Marine Corps (from 1834 onward) and, when directed by the President
(or Congress during time of war), the United States Coast Guard, as a service within the Navy, though each remain independent service branches. The Department
of the Navy was an Executive Department and the Secretary of the Navy was a member of the President's cabinet until 1949, when amendments to the National
Security Act of 1947 changed the name of the National Military Establishment to the Department of Defense and made it an Executive Department. The Department of
the Navy then became, along with the Department of the Army and Department of the Air Force, a Military Department within the Department of Defense: subject to
the authority, direction and control of the Secretary of Defense.
</item 14>

<item 15>
New Deal
By 1936, the term ``liberal ''typically was used for supporters of the New Deal and`` conservative'' for its opponents. From 1934 to 1938, Roosevelt was
assisted in his endeavors by a ``pro-spender ''majority in Congress (drawn from two - party, competitive, non-machine, progressive and left party districts). In
the 1938 midterm election, Roosevelt and his liberal supporters lost control of Congress to the bipartisan conservative coalition. Many historians distinguish
between a`` First New Deal'' (1933 -- 1934) and a ``Second New Deal ''(1935 -- 1938), with the second one more liberal and more controversial.
</item 15>

<item 16>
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
</item 16>

<item 17>
44th United States Congress
The Forty-fourth United States Congress was a meeting of the legislative branch of the United States federal government, consisting of the United States Senate
and the United States House of Representatives. It met in Washington, D.C. from March 4, 1875, to March 4, 1877, during the seventh and eighth years of Ulysses
S. Grant's presidency. The apportionment of seats in the House of Representatives was based on the Ninth Census of the United States in 1870. For the first time
since the American Civil War, the House had a Democratic majority. The Senate maintained a Republican majority.
</item 17>

<item 18>
Affirmative action in the United States
On July 26, Truman mandated the end of hiring and employment discrimination in the federal government, reaffirming FDR's order of 1941.:40 He issued two
executive orders on July 26, 1948: Executive Order 9980 and Executive Order 9981. Executive Order 9980, named Regulations Governing for Employment Practices
within the Federal Establishment, instituted fair employment practices in the civilian agencies of the federal government. The order created the position of
Fair Employment Officer. The order "established in the Civil Service Commission a Fair Employment Board of not less than seven persons." Executive Order 9981,
named Establishing the President's Committee on Equality of Treatment and Opportunity in the Armed Services, called for the integration of the Armed Forces and
the creation of the National Military Establishment to carry out the executive order.
</item 18>

<item 19>
North American Free Trade Agreement
The earlier Canada -- United States Free Trade Agreement had been controversial and divisive in Canada, and the 1988 Canadian election involved discussion on
the issue. In that election, more Canadians voted for anti-free trade parties (the Liberals and the New Democrats) but the split caused more seats in parliament
to be won by the pro-free trade Progressive Conservatives (PCs). Mulroney and the PCs had a parliamentary majority and were easily able to pass the 1987 Canada
- U.S. FTA and NAFTA bills. However, he was replaced as Conservative leader and prime minister by Kim Campbell. Campbell led the PC party into the 1993 election
where they were decimated by the Liberal Party under Jean Chrétien, who had campaigned on a promise to renegotiate or abrogate NAFTA; however, Chrétien
subsequently negotiated two supplemental agreements with the new U.S. president. In the U.S., Bush, who had worked to ``fast track ''the signing prior to the
end of his term, ran out of time and had to pass the required ratification and signing of the implementation law to incoming president Bill Clinton.
</item 19>

<item 20>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 20>

<item 21>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 21>

<item 22>
Twenty-fifth Amendment to the United States Constitution
On July 21, 2007, President Bush again invoked Section 3 in response to having to undergo a colonoscopy, temporarily transferring his powers to Vice President
Cheney. President Bush invoked Section 3 at 7: 16 a.m. EDT. He reclaimed his powers at 9: 21 a.m. EDT. As happened in 2002, Bush specifically cited Section 3
when he transferred the Presidential powers to the Vice President and when he reclaimed those powers.
</item 22>

<item 23>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 23>

<item 24>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 24>

<item 25>
Political party
The modern Conservative Party was created out of the 'Pittite' Tories of the early 19th century. In the late 1820s disputes over political reform broke up this
grouping. A government led by the Duke of Wellington collapsed amidst dire election results. Following this disaster Robert Peel set about assembling a new
coalition of forces. Peel issued the Tamworth Manifesto in 1834 which set out the basic principles of Conservatism; – the necessity in specific cases of reform
in order to survive, but an opposition to unnecessary change, that could lead to "a perpetual vortex of agitation". Meanwhile, the Whigs, along with free trade
Tory followers of Robert Peel, and independent Radicals, formed the Liberal Party under Lord Palmerston in 1859, and transformed into a party of the growing
urban middle-class, under the long leadership of William Ewart Gladstone.
</item 25>

<item 26>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 26>

<item 27>
Political party
At the same time, the political party reached its modern form, with a membership disciplined through the use of a party whip and the implementation of efficient
structures of control. The Home Rule League Party, campaigning for Home Rule for Ireland in the British Parliament was fundamentally changed by the great Irish
political leader Charles Stewart Parnell in the 1880s. In 1882, he changed his party's name to the Irish Parliamentary Party and created a well-organized grass
roots structure, introducing membership to replace "ad hoc" informal groupings. He created a new selection procedure to ensure the professional selection of
party candidates committed to taking their seats, and in 1884 he imposed a firm 'party pledge' which obliged MPs to vote as a bloc in parliament on all
occasions. The creation of a strict party whip and a formal party structure was unique at the time. His party's efficient structure and control contrasted with
the loose rules and flexible informality found in the main British parties; – they soon came to model themselves on the Parnellite model.
</item 27>

<item 28>
Powers of the United States Congress
In 1993, one writer noted ``Congress's war power has become the most flagrantly disregarded provision in the Constitution, ''and that the`` real erosion (of
Congressional authority to declare war) began after World War II.'' President George H.W. Bush claimed he could begin Operation Desert Storm and launch a
``deliberate, unhurried, post -- Cold War decision to start a war ''without Congressional approval. Critics charge that President George W. Bush largely
initiated the Iraq War with little debate in Congress or consultation with Congress, despite a Congressional vote on military force authorization. Disagreement
about the extent of congressional versus presidential power regarding war has been present periodically throughout the nation's history.
</item 28>

<item 29>
Political party
More commonly, in cases where there are three or more parties, no one party is likely to gain power alone, and parties work with each other to form coalition
governments. This has been an emerging trend in the politics of the Republic of Ireland since the 1980s and is almost always the case in Germany on national and
state level, and in most constituencies at the communal level. Furthermore, since the forming of the Republic of Iceland there has never been a government not
led by a coalition (usually of the Independence Party and one other (often the Social Democratic Alliance). A similar situation exists in the Republic of
Ireland; since 1989, no one party has held power on its own. Since then, numerous coalition governments have been formed. These coalitions have been exclusively
led by one of either Fianna Fáil or Fine Gael. Political change is often easier with a coalition government than in one-party or two-party dominant
systems.[dubious – discuss] If factions in a two-party system are in fundamental disagreement on policy goals, or even principles, they can be slow to make
policy changes, which appears to be the case now in the U.S. with power split between Democrats and Republicans.
</item 29>

<item 30>
Appropriation bill
According to the Origination Clause of the United States Constitution, all bills for raising revenue, generally tax bills, must originate in the House of
Representatives, similar to the Westminster system requirement that all money bills originate in the lower house. Traditionally, though, appropriation bills
also originate in the House of Representatives. House appropriations bills begin with ``H.R. '', meaning`` House of Representatives''. In reference to revenue
bills, the Constitution also states that the ``Senate may propose or concur with Amendments as on other Bills. ''As with revenue bills, the Senate and House
each drafts and considers its own appropriation bill. The Senate then`` cuts - and - pastes,'' substituting the language of its version of a particular
appropriation bill for the language of the House bill, then agrees to the bill as amended.
</item 30>

<item 31>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 31>

<item 32>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 32>

<item 33>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 33>

<item 34>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 34>

<item 35>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 35>

<item 36>
African Americans in the United States Congress
As a result of these measures, blacks acquired the right to vote across the Southern states. In several states (notably Mississippi and South Carolina), blacks
were the majority of the population. By forming coalitions with pro-Union whites, Republicans took control of the state legislatures. At the time, state
legislatures elected the members of the US Senate. During Reconstruction, only the state legislature of Mississippi elected any black senators. On February 25,
1870, Hiram Rhodes Revels was seated as the first black member of the Senate, while Blanche Bruce, also of Mississippi, seated in 1875, was the second. Revels
was the first black member of the Congress overall.
</item 36>

<item 37>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 37>

<item 38>
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 38>

<item 39>
Dwight D. Eisenhower
As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses,
Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP.
Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive
Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect
progressivism or I won't be with them anymore."
</item 39>

<item 40>
First Rutte cabinet
The First Rutte cabinet, also called the Rutte–Verhagen cabinet was the cabinet of the Netherlands from 14 October 2010 until 5 November 2012. The cabinet was
formed by the political parties People's Party for Freedom and Democracy (VVD) and the Christian Democratic Appeal (CDA) after the election of 2010. The
right-wing cabinet was a minority government in the House of Representatives but was supported by the Party for Freedom (PVV) for a majority. It was the first
of three cabinets of Mark Rutte, the Leader of the People's Party for Freedom and Democracy as Prime Minister, with Maxime Verhagen the Leader of the Christian
Democratic Appeal serving as Deputy Prime Minister.
</item 40>

<item 41>
History of Australia
Politically, Robert Menzies and the Liberal Party of Australia dominated much of the immediate post war era, defeating the Labor government of Ben Chifley in
1949, in part over a Labor proposal to nationalise banks and following a crippling coal strike led by the Australian Communist Party. Menzies became the
country's longest-serving Prime Minister and the Liberal party, in coalition with the rural based Country Party, won every federal election until 1972.
</item 41>

<item 42>
Party leaders of the United States Senate
The Senate Majority and Minority Leaders are two United States Senators and members of the party leadership of the United States Senate. These leaders serve as
the chief Senate spokespeople for the political parties respectively holding the majority and the minority in the United States Senate, and manage and schedule
the legislative and executive business of the Senate. They are elected to their positions in the Senate by their respective party caucuses, the Senate
Democratic Caucus and the Senate Republican Conference.
</item 42>

<item 43>
Speaker of the United States House of Representatives
The Speaker of the House is the presiding officer of the United States House of Representatives. The office was established in 1789 by Article I, Section 2 of
the United States Constitution. The Speaker is the political and parliamentary leader of the House of Representatives, and is simultaneously the House's
presiding officer, de facto leader of the body's majority party, and the institution's administrative head. Speakers also perform various other administrative
and procedural functions. Given these several roles and responsibilities, the Speaker usually does not personally preside over debates. That duty is instead
delegated to members of the House from the majority party. Neither does the Speaker regularly participate in floor debates nor vote.
</item 43>

<item 44>
Party leaders of the United States House of Representatives
The style and role of any minority leader is influenced by a variety of elements, including personality and contextual factors, such as the size and cohesion of
the minority party, whether his or her party controls the White House, the general political climate in the House, and the controversy that is sometimes
associated with the legislative agenda. Despite the variability of these factors, there are a number of institutional obligations associated with this position.
Many of these assignments or roles are spelled out in the House rule book. Others have devolved upon the position in other ways. To be sure, the minority leader
is provided with extra staff resources—beyond those accorded him or her as a Representative—to assist in carrying out diverse leadership functions. Worth
emphasis is that there are limits on the institutional role of the minority leader, because the majority party exercises disproportionate influence over the
agenda, partisan ratios on committees, staff resources, administrative operations, and the day-to-day schedule and management of floor activities.
</item 44>

<item 45>
115th United States Congress
The One Hundred Fifteenth United States Congress is the current meeting of the legislative branch of the United States federal government, composed of the
Senate and the House of Representatives. It meets in Washington, D.C. from January 3, 2017, to January 3, 2019, during the final weeks of the Obama presidency
and the first two years of Donald Trump's presidency. The November 2016 elections maintained Republican control of both the House and Senate.
</item 45>

<item 46>
Two-party system
A two - party system is a party system where two major political parties dominate the government. One of the two parties typically holds a majority in the
legislature and is usually referred to as the majority or governing party while the other is the minority or opposition party. Around the world, the term has
different senses. For example, in the United States, Jamaica, and Malta, the sense of two party system describes an arrangement in which all or nearly all
elected officials belong to one of the only two major parties, and third parties rarely win any seats in the legislature. In such arrangements, two - party
systems are thought to result from various factors like winner takes all election rules. In such systems, while chances for third party candidates winning
election to major national office are remote, it is possible for groups within the larger parties, or in opposition to one or both of them, to exert influence
on the two major parties.
</item 46>

<item 47>
1936 United States presidential election
Roosevelt won in a landslide, carrying 46 of the 48 states and bringing in many additional Democratic members of Congress. After Lyndon B. Johnson's 61.1
percent share of the popular vote in 1964, Roosevelt's 60.8 percent is the second - largest percentage in U.S. history since the nearly unopposed election of
James Monroe in 1820, and his 98.5% of the electoral vote is the highest in two - party competition. Roosevelt won the largest number of electoral votes ever
recorded at that time, so far only surpassed by Ronald Reagan in 1984, when seven more electoral votes were available to contest. Garner won the highest
percentage of the electoral vote of any vice president. Landon became the second official major - party candidate since the current system was established to
win fewer than ten electoral votes by tying William Howard Taft, who won eight votes in his unsuccessful re-election campaign in 1912. No major - party
candidate has won so few electoral votes since this election. The closest anyone has come was Reagan's 1984 opponent Walter Mondale, who won only thirteen
electoral votes.
</item 47>

<item 48>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 48>

<item 49>
Powers of the United States Congress
The Constitution also gives Congress an important role in national defense, including the exclusive power to declare war, to raise and maintain the armed
forces, and to make rules for the military. Some critics charge that the executive branch has usurped Congress's Constitutionally - defined task of declaring
war. While historically presidents initiated the process for going to war, they asked for and received formal war declarations from Congress for the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I, and World War II, although President Theodore Roosevelt's military move into Panama
in 1903 did not get Congressional assent. Presidents have initiated war without Congressional war declarations; Truman called the Korean War a ``police action
''and the Vietnam War lasted over a decade without a declaration of war. In 1970, Time magazine noted:`` All told, it has been calculated, U.S. presidents have
ordered troops into position or action without a formal congressional declaration a total of 149 times'' before 1970.
</item 49>

<item 50>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 50>
=== END ITEM id=0316d716cfdf24c1 ===
