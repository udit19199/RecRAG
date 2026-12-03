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

=== ITEM id=8d5aba6afd38cfe3 ===
Gold sentences and facts:
Sentence 0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats. Republicans defeated five Democratic incumbents:
  Fact 0.0: The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015.
  Fact 0.1: The Republicans had not controlled the Senate since January 2007.
  Fact 0.2: The Republicans needed a net gain of at least six seats to obtain a majority.
  Fact 0.3: The Republicans held all of their seats.
  Fact 0.4: The Republicans gained nine Democratic-held seats.
  Fact 0.5: Republicans defeated five Democratic incumbents.
Sentence 1: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the 109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the 71st Congress of 1929 -- 1931.
  Fact 1.0: The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government.
  Fact 1.1: The One Hundred Fourteenth United States Congress was composed of the United States Senate and the United States House of Representatives.
  Fact 1.2: The One Hundred Fourteenth United States Congress met in Washington, D.C. from January 3, 2015, to January 3, 2017.
  Fact 1.3: The One Hundred Fourteenth United States Congress met during the final two full years of Barack Obama's presidency.
  Fact 1.4: The 2014 elections gave the Republicans control of the Senate.
  Fact 1.5: The 2014 elections gave the Republicans control of both houses of Congress.
  Fact 1.6: The Republicans had control of the Senate for the first time since the 109th Congress.
  Fact 1.7: The One Hundred Fourteenth Congress began with 248 seats in the House of Representatives.
  Fact 1.8: The One Hundred Fourteenth Congress began with 54 seats in the Senate.
  Fact 1.9: The One Hundred Fourteenth Congress began with the largest Republican majority since the 71st Congress of 1929–1931.
Sentence 2: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
  Fact 2.0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate.
  Fact 2.1: The Standing Rules of the Senate govern the Senate's procedure.
  Fact 2.2: The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution.
  Fact 2.3: The Constitution states: 'Each House may determine the rules of its proceedings...'

Retrieved items:
<item 1>
Standing Rules of the United States Senate
The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish
rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
</item 1>

<item 2>
Green Party of the United States
Green Party of the United States Chairperson Green National Committee Founded April 2001; 17 years ago (2001 - 04) Split from Greens / Green Party USA Preceded
by Citizens Party Association of State Green Parties Headquarters 6411 Orchard Avenue, Suite 101, Takoma Park, Maryland 20912 Newspaper Green Pages Youth wing
Young Greens Women's wing National Women's Caucus LGBT wing Lavender Greens Latinx wing Latinx Caucus Black wing Black Caucus Ideology Anti-capitalism
Eco-socialism Green politics Political position Left - wing International affiliation Global Greens Continental affiliation Federation of the Green Parties of
the Americas Colors Green Seats in the Senate 0 / 100 Seats in the House 0 / 435 Governorships 0 / 50 State Upper House Seats 0 / 1,972 State Lower House Seats
2 / 5,411 Territorial Governorships 0 / 6 Territorial Upper Chamber Seats 0 / 97 Territorial Lower Chamber Seats 0 / 91 Other elected offices 156 (2018) Website
gp.org Politics of United States Political parties Elections
</item 2>

<item 3>
115th United States Congress
The One Hundred Fifteenth United States Congress is the current meeting of the legislative branch of the United States federal government, composed of the
Senate and the House of Representatives. It meets in Washington, D.C. from January 3, 2017, to January 3, 2019, during the final weeks of the Obama presidency
and the first two years of Donald Trump's presidency. The November 2016 elections maintained Republican control of both the House and Senate.
</item 3>

<item 4>
Montana
However, at the state level, the pattern of split ticket voting and divided government holds. Democrats currently hold one of the state's U.S. Senate seats, as
well as four of the five statewide offices (Governor, Superintendent of Public Instruction, Secretary of State and State Auditor). The lone congressional
district has been Republican since 1996 and in 2014 Steve Daines won one of the state's Senate seats for the GOP. The Legislative branch had split party control
between the house and senate most years between 2004 and 2010, when the mid-term elections returned both branches to Republican control. The state Senate is, as
of 2015, controlled by the Republicans 29 to 21, and the State House of Representatives at 59 to 41.
</item 4>

<item 5>
African Americans in the United States Congress
As a result of these measures, blacks acquired the right to vote across the Southern states. In several states (notably Mississippi and South Carolina), blacks
were the majority of the population. By forming coalitions with pro-Union whites, Republicans took control of the state legislatures. At the time, state
legislatures elected the members of the US Senate. During Reconstruction, only the state legislature of Mississippi elected any black senators. On February 25,
1870, Hiram Rhodes Revels was seated as the first black member of the Senate, while Blanche Bruce, also of Mississippi, seated in 1875, was the second. Revels
was the first black member of the Congress overall.
</item 5>

<item 6>
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 6>

<item 7>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 7>

<item 8>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 8>

<item 9>
United States Congress
The Congress meets in the United States Capitol in Washington, D.C. Both senators and representatives are chosen through direct election, though vacancies in
the Senate may be filled by a gubernatorial appointment. Congress has 535 voting members: 435 Representatives and 100 Senators. The House of Representatives has
six non-voting members representing Puerto Rico, American Samoa, Guam, the Northern Mariana Islands, the U.S. Virgin Islands, and Washington, D.C. in addition
to its 435 voting members. Although they can not vote, these members can sit on congressional committees and introduce legislation.
</item 9>

<item 10>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 10>

<item 11>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 11>

<item 12>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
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
Georgia General Assembly
The Georgia General Assembly began as a unicameral body in 1777 but changed to a bicameral legislature in 1789. It is now made up of a Senate (the upper house)
and a House of Representatives (the lower house). The Senate has 56 members while the House of Representatives has 180. Members from each body serve for two
years, but have no limit to the number of times they can be re-elected. Both senators and representatives are elected from their constituents' districts.
</item 14>

<item 15>
Article One of the United States Constitution
Supreme Court has often reaffirmed Congress's exclusive hold on this power (e.g. Burns v. Wilson, 346 U.S. 137 (1953)). Congress used this power twice soon
after World War II with the enactment of two statutes: the Uniform Code of Military Justice to improve the quality and fairness of courts martial and military
justice, and the Federal Tort Claims Act which among other rights had allowed military service persons to sue for damages until the U.S. Supreme Court repealed
that section of the statute in a divisive series of cases, known collectively as the Feres Doctrine.
</item 15>

<item 16>
Political party
At the same time, the political party reached its modern form, with a membership disciplined through the use of a party whip and the implementation of efficient
structures of control. The Home Rule League Party, campaigning for Home Rule for Ireland in the British Parliament was fundamentally changed by the great Irish
political leader Charles Stewart Parnell in the 1880s. In 1882, he changed his party's name to the Irish Parliamentary Party and created a well-organized grass
roots structure, introducing membership to replace "ad hoc" informal groupings. He created a new selection procedure to ensure the professional selection of
party candidates committed to taking their seats, and in 1884 he imposed a firm 'party pledge' which obliged MPs to vote as a bloc in parliament on all
occasions. The creation of a strict party whip and a formal party structure was unique at the time. His party's efficient structure and control contrasted with
the loose rules and flexible informality found in the main British parties; – they soon came to model themselves on the Parnellite model.
</item 16>

<item 17>
Appropriation bill
According to the Origination Clause of the United States Constitution, all bills for raising revenue, generally tax bills, must originate in the House of
Representatives, similar to the Westminster system requirement that all money bills originate in the lower house. Traditionally, though, appropriation bills
also originate in the House of Representatives. House appropriations bills begin with ``H.R. '', meaning`` House of Representatives''. In reference to revenue
bills, the Constitution also states that the ``Senate may propose or concur with Amendments as on other Bills. ''As with revenue bills, the Senate and House
each drafts and considers its own appropriation bill. The Senate then`` cuts - and - pastes,'' substituting the language of its version of a particular
appropriation bill for the language of the House bill, then agrees to the bill as amended.
</item 17>

<item 18>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 18>

<item 19>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 19>

<item 20>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 20>

<item 21>
Speaker of the United States House of Representatives
The Speaker of the House is the presiding officer of the United States House of Representatives. The office was established in 1789 by Article I, Section 2 of
the United States Constitution. The Speaker is the political and parliamentary leader of the House of Representatives, and is simultaneously the House's
presiding officer, de facto leader of the body's majority party, and the institution's administrative head. Speakers also perform various other administrative
and procedural functions. Given these several roles and responsibilities, the Speaker usually does not personally preside over debates. That duty is instead
delegated to members of the House from the majority party. Neither does the Speaker regularly participate in floor debates nor vote.
</item 21>

<item 22>
North Carolina
In 2012, the state elected a Republican Governor (Pat McCrory) and Lieutenant Governor (Dan Forest) for the first time in more than two decades, while also
giving the Republicans veto-proof majorities in both the State House of Representatives and the State Senate. Several U.S. House of Representatives seats also
flipped control, with the Republicans holding nine seats to the Democrats' four. In the 2014 mid-term elections, Republican David Rouzer won the state's Seventh
Congressional District seat, increasing the congressional delegation party split to 10-3 in favor of the GOP.
</item 22>

<item 23>
Powers of the United States Congress
In 1993, one writer noted ``Congress's war power has become the most flagrantly disregarded provision in the Constitution, ''and that the`` real erosion (of
Congressional authority to declare war) began after World War II.'' President George H.W. Bush claimed he could begin Operation Desert Storm and launch a
``deliberate, unhurried, post -- Cold War decision to start a war ''without Congressional approval. Critics charge that President George W. Bush largely
initiated the Iraq War with little debate in Congress or consultation with Congress, despite a Congressional vote on military force authorization. Disagreement
about the extent of congressional versus presidential power regarding war has been present periodically throughout the nation's history.
</item 23>

<item 24>
111th United States Congress
The One Hundred Eleventh United States Congress was a meeting of the legislative branch of the United States federal government from January 3, 2009, until
January 3, 2011. It began during the last two weeks of the George W. Bush administration, with the remainder spanning the first two years of Barack Obama's
presidency. It was composed of the Senate and the House of Representatives. The apportionment of seats in the House was based on the 2000 U.S. Census. In the
November 4, 2008, elections, the Democratic Party increased its majorities in both chambers, giving President Obama a Democratic majority in the legislature for
the first two years of his presidency. A new delegate seat was created for the Northern Mariana Islands. The 111th Congress had the most experienced members in
history: at the start of the 111th Congress, the average member of the House had served 10.3 years, while the average Senator had served 13.4 years. This
Congress has been considered one of the most productive Congresses in history in terms of legislation passed since the 89th Congress, during Lyndon B. Johnson's
Great Society.
</item 24>

<item 25>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 25>

<item 26>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 26>

<item 27>
44th United States Congress
The Forty-fourth United States Congress was a meeting of the legislative branch of the United States federal government, consisting of the United States Senate
and the United States House of Representatives. It met in Washington, D.C. from March 4, 1875, to March 4, 1877, during the seventh and eighth years of Ulysses
S. Grant's presidency. The apportionment of seats in the House of Representatives was based on the Ninth Census of the United States in 1870. For the first time
since the American Civil War, the House had a Democratic majority. The Senate maintained a Republican majority.
</item 27>

<item 28>
Twelfth Amendment to the United States Constitution
The person having the greatest number of votes as Vice-President, shall be the Vice-President, if such number be a majority of the whole number of Electors
appointed, and if no person have a majority, then from the two highest numbers on the list, the Senate shall choose the Vice-President; a quorum for the purpose
shall consist of two - thirds of the whole number of Senators, and a majority of the whole number shall be necessary to a choice. But no person constitutionally
ineligible to the office of President shall be eligible to that of Vice-President of the United States.
</item 28>

<item 29>
President of the Senate
The Vice President of the United States is assigned the responsibility of presiding over the Senate and designated as its president by the United States
Constitution. The vice president, as President of the Senate, has the authority (ex officio, for he or she is not an elected member of the Senate) to cast a tie
- breaking vote. Other than this, the rules of the Senate grant its president very little power (in contrast to the powerful office of Speaker of the House of
Representatives).
</item 29>

<item 30>
Party leaders of the United States House of Representatives
The style and role of any minority leader is influenced by a variety of elements, including personality and contextual factors, such as the size and cohesion of
the minority party, whether his or her party controls the White House, the general political climate in the House, and the controversy that is sometimes
associated with the legislative agenda. Despite the variability of these factors, there are a number of institutional obligations associated with this position.
Many of these assignments or roles are spelled out in the House rule book. Others have devolved upon the position in other ways. To be sure, the minority leader
is provided with extra staff resources—beyond those accorded him or her as a Representative—to assist in carrying out diverse leadership functions. Worth
emphasis is that there are limits on the institutional role of the minority leader, because the majority party exercises disproportionate influence over the
agenda, partisan ratios on committees, staff resources, administrative operations, and the day-to-day schedule and management of floor activities.
</item 30>

<item 31>
Texas House of Representatives
The Speaker of the House is the presiding officer and highest - ranking member of the House. The Speaker's duties include maintaining order within the House,
recognizing members during debate, ruling on procedural matters, appointing members to the various committees and sending bills for committee review. The
Speaker pro tempore is primarily a ceremonial position, but does, by long - standing tradition, preside over the House during its consideration of local and
consent bills.
</item 31>

<item 32>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 32>

<item 33>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 33>

<item 34>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 34>

<item 35>
2017 Speaker of the United States House of Representatives election
An election for the Speaker of the U.S. House of Representatives took place on January 3, 2017, during the opening day of the 115th United States Congress. The
incumbent speaker, Paul Ryan, was re-elected. The election took place following the Republican Party's victory in the United States House of Representatives
elections, 2016.
</item 35>

<item 36>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 36>

<item 37>
Powers of the United States Congress
The Constitution also gives Congress an important role in national defense, including the exclusive power to declare war, to raise and maintain the armed
forces, and to make rules for the military. Some critics charge that the executive branch has usurped Congress's Constitutionally - defined task of declaring
war. While historically presidents initiated the process for going to war, they asked for and received formal war declarations from Congress for the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I, and World War II, although President Theodore Roosevelt's military move into Panama
in 1903 did not get Congressional assent. Presidents have initiated war without Congressional war declarations; Truman called the Korean War a ``police action
''and the Vietnam War lasted over a decade without a declaration of war. In 1970, Time magazine noted:`` All told, it has been calculated, U.S. presidents have
ordered troops into position or action without a formal congressional declaration a total of 149 times'' before 1970.
</item 37>

<item 38>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 38>

<item 39>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 39>

<item 40>
Two-party system
A two - party system is a party system where two major political parties dominate the government. One of the two parties typically holds a majority in the
legislature and is usually referred to as the majority or governing party while the other is the minority or opposition party. Around the world, the term has
different senses. For example, in the United States, Jamaica, and Malta, the sense of two party system describes an arrangement in which all or nearly all
elected officials belong to one of the only two major parties, and third parties rarely win any seats in the legislature. In such arrangements, two - party
systems are thought to result from various factors like winner takes all election rules. In such systems, while chances for third party candidates winning
election to major national office are remote, it is possible for groups within the larger parties, or in opposition to one or both of them, to exert influence
on the two major parties.
</item 40>

<item 41>
United States budget process
There is no obligation for either or both houses of Congress to pass a budget resolution. There may not be a resolution every year; if none is established, the
previous year's resolution remains in force. For example, the Senate has not passed a budget resolution for FY2011, FY2012, or FY2013, and passed the FY2014
budget resolution on March 23, 2013, 23 days before the April 15 deadline set by the No Budget, No Pay Act of 2013. This was the first budget resolution passed
by the Senate since a FY2010 budget passed on April 29, 2009. The House and Senate may propose a budget independently of the President's budget. For example,
for the 2014 budget process, the House prepared its budget proposal on March 21 and the Senate proposed a budget on March 23, while the President's budget was
not submitted until April 10.
</item 41>

<item 42>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 42>

<item 43>
House of Representatives (Nigeria)
The current House of Representatives, formed following elections held in April 2015, has a total of 360 members who are elected in single - member
constituencies using the simple majority (or first - past - the - post) system. Members serve four - year terms. The Speaker of the Nigerian House of
Representatives is the presiding officer of the house.
</item 43>

<item 44>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 44>

<item 45>
Party leaders of the United States Senate
The Senate Majority and Minority Leaders are two United States Senators and members of the party leadership of the United States Senate. These leaders serve as
the chief Senate spokespeople for the political parties respectively holding the majority and the minority in the United States Senate, and manage and schedule
the legislative and executive business of the Senate. They are elected to their positions in the Senate by their respective party caucuses, the Senate
Democratic Caucus and the Senate Republican Conference.
</item 45>

<item 46>
United States House of Representatives
The composition of the House is established by Article One of the United States Constitution. The House is composed of Representatives who sit in congressional
districts that are allocated to each of the 50 states on a basis of population as measured by the U.S. Census, with each district entitled to one
representative. Since its inception in 1789, all Representatives have been directly elected. The total number of voting representatives is fixed by law at 435.
As of the 2010 Census, the largest delegation is that of California, with fifty - three representatives. Seven states have the smallest delegation possible, a
single representative: Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
</item 46>

<item 47>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 47>

<item 48>
1886 United States House of Representatives elections
Elections to the United States House of Representatives were held in 1886 for Representatives to the 50th Congress, taking place in the middle of President
Grover Cleveland's first term.
</item 48>

<item 49>
Political party
More commonly, in cases where there are three or more parties, no one party is likely to gain power alone, and parties work with each other to form coalition
governments. This has been an emerging trend in the politics of the Republic of Ireland since the 1980s and is almost always the case in Germany on national and
state level, and in most constituencies at the communal level. Furthermore, since the forming of the Republic of Iceland there has never been a government not
led by a coalition (usually of the Independence Party and one other (often the Social Democratic Alliance). A similar situation exists in the Republic of
Ireland; since 1989, no one party has held power on its own. Since then, numerous coalition governments have been formed. These coalitions have been exclusively
led by one of either Fianna Fáil or Fine Gael. Political change is often easier with a coalition government than in one-party or two-party dominant
systems.[dubious – discuss] If factions in a two-party system are in fundamental disagreement on policy goals, or even principles, they can be slow to make
policy changes, which appears to be the case now in the U.S. with power split between Democrats and Republicans.
</item 49>

<item 50>
Tanzania
The U.S. Senate passed a reform bill in May 2010, following the House which passed a bill in December 2009. These bills must now be reconciled. The New York
Times provided a comparative summary of the features of the two bills, which address to varying extent the principles enumerated by the Obama administration.
For instance, the Volcker Rule against proprietary trading is not part of the legislation, though in the Senate bill regulators have the discretion but not the
obligation to prohibit these trades.
</item 50>
=== END ITEM id=8d5aba6afd38cfe3 ===

=== ITEM id=4fae5af637096164 ===
Gold sentences and facts:
Sentence 0: Jessie Woodrow Wilson Sayre (August 28, 1887 – January 15, 1933) was a daughter of US President Woodrow Wilson and Ellen Louise Axson. She was a political activist, and "She worked vigorously for women's suffrage, social issues, and to promote her father's call for a League of Nations, and emerged as a force in the Massachusetts Democratic Party."
  Fact 0.0: Jessie Woodrow Wilson Sayre was born on August 28, 1887
  Fact 0.1: Jessie Woodrow Wilson Sayre died on January 15, 1933
  Fact 0.2: Jessie Woodrow Wilson Sayre was a daughter of US President Woodrow Wilson and Ellen Louise Axson
  Fact 0.3: Jessie Woodrow Wilson Sayre was a political activist
  Fact 0.4: Jessie Woodrow Wilson Sayre worked vigorously for women's suffrage and social issues
  Fact 0.5: Jessie Woodrow Wilson Sayre worked to promote her father's call for a League of Nations
  Fact 0.6: Jessie Woodrow Wilson Sayre emerged as a force in the Massachusetts Democratic Party
Sentence 1: On October 28, 1919, Congress passed the Volstead Act, the popular name for the National Prohibition Act, over President Woodrow Wilson's veto. The act established the legal definition of intoxicating liquors as well as penalties for producing them. Although the Volstead Act prohibited the sale of alcohol, the federal government lacked resources to enforce it.
  Fact 1.0: On October 28, 1919, Congress passed the Volstead Act
  Fact 1.1: The Volstead Act is the popular name for the National Prohibition Act
  Fact 1.2: Congress passed the Volstead Act over President Woodrow Wilson's veto
  Fact 1.3: The Volstead Act established the legal definition of intoxicating liquors
  Fact 1.4: The Volstead Act established penalties for producing intoxicating liquors
  Fact 1.5: The Volstead Act prohibited the sale of alcohol
  Fact 1.6: The federal government lacked resources to enforce the Volstead Act's prohibition of alcohol sales

Retrieved items:
<item 1>
Twenty-fifth Amendment to the United States Constitution
On July 21, 2007, President Bush again invoked Section 3 in response to having to undergo a colonoscopy, temporarily transferring his powers to Vice President
Cheney. President Bush invoked Section 3 at 7: 16 a.m. EDT. He reclaimed his powers at 9: 21 a.m. EDT. As happened in 2002, Bush specifically cited Section 3
when he transferred the Presidential powers to the Vice President and when he reclaimed those powers.
</item 1>

<item 2>
William McKinley
William McKinley Jr. (January 29, 1843 – September 14, 1901) was the 25th president of the United States, serving from March 4, 1897, until his assassination
six months into his second term. During his presidency, McKinley led the nation to victory in the Spanish–American War, raised protective tariffs to promote
American industry and kept the nation on the gold standard in a rejection of free silver (effectively, expansionary monetary policy).
</item 2>

<item 3>
Prohibition in the United States
Prohibition in the United States was a nationwide constitutional ban on the production, importation, transportation, and sale of alcoholic beverages from 1920
to 1933.
</item 3>

<item 4>
Office of National Drug Control Policy
Office of National Drug Control Policy Agency overview Formed October 27, 1986; 30 years ago (1986 - 10 - 27) Headquarters Washington, D.C., U.S. Annual budget
$31.4 billion Agency executive Richard Baum (Acting), Director Parent agency Executive Office of the President Website
usa.gov/federal-agencies/office-of-national-drug-control-policy
</item 4>

<item 5>
George Stephanopoulos
George Stephanopoulos Senior Advisor to the President In office June 7, 1993 -- December 10, 1996 President Bill Clinton Preceded by Bruce Lindsey Succeeded by
Sidney Blumenthal White House Director of Communications In office January 20, 1993 -- June 7, 1993 President Bill Clinton Preceded by Margaret Tutwiler
Succeeded by Mark Gearan Personal details George Robert Stephanopoulos (1961 - 02 - 10) February 10, 1961 (age 57) Fall River, Massachusetts, U.S. Political
party Democratic Spouse (s) Alexandra Wentworth (m. 2001) Children Education Columbia University (BA) Balliol College, Oxford (MA) Website Official website
</item 5>

<item 6>
Eighteenth Amendment to the United States Constitution
The Eighteenth Amendment (Amendment XVIII) of the United States Constitution effectively established the prohibition of alcoholic beverages in the United States
by declaring the production, transport, and sale of alcohol (though not the consumption or private possession) illegal. The separate Volstead Act set down
methods for enforcing the Eighteenth Amendment, and defined which ``intoxicating liquors ''were prohibited, and which were excluded from prohibition (e.g., for
medical and religious purposes). The Amendment was the first to set a time delay before it would take effect following ratification, and the first to set a time
limit for its ratification by the states. The requisite number of states had ratified it by January 16, 1919, with the amendment taking effect on January 16,
1920.
</item 6>

<item 7>
David Gardiner Tyler
David Gardiner Tyler (July 12, 1846 – September 5, 1927), was a U.S. Democratic Party politician and the ninth child and fourth son of John Tyler, the tenth
President of the United States.
</item 7>

<item 8>
Prohibition in the United States
On October 28, 1919, Congress passed the Volstead Act, the popular name for the National Prohibition Act, over President Woodrow Wilson's veto. The act
established the legal definition of intoxicating liquors as well as penalties for producing them. Although the Volstead Act prohibited the sale of alcohol, the
federal government lacked resources to enforce it.
</item 8>

<item 9>
Michael Gerald Ford
Michael Gerald Ford (born March 14, 1950) is the oldest of four children of U.S. President Gerald R. Ford and Betty Ford. Prior to his birth, Ford's mother
wanted to name him after his father. However, Ford's father had always disliked being called "Junior" and he refused to "inflict the nickname on any son." The
Fords settled on his name as a compromise.
</item 9>

<item 10>
1968 United States presidential election
Incumbent Democratic President Lyndon B. Johnson had been the early front - runner for his party's nomination, but he announced his withdrawal from the race
after anti-Vietnam War candidate Eugene McCarthy finished second in the New Hampshire primary. McCarthy, former Attorney General Robert F. Kennedy, and Vice
President Humphrey emerged as the three major candidates in the Democratic primaries until Kennedy was assassinated in June 1968. Humphrey won the presidential
nomination at the 1968 Democratic National Convention, which saw numerous anti-war protests. Nixon entered the 1968 Republican primaries as the front - runner,
and he defeated Nelson Rockefeller, Ronald Reagan, and other candidates at the 1968 Republican National Convention to win his party's nomination. Governor
George Wallace of Alabama ran on the American Independent Party ticket, campaigning in favor of racial segregation.
</item 10>
=== END ITEM id=4fae5af637096164 ===

=== ITEM id=856f640d1af878bd ===
Gold sentences and facts:
Sentence 0: A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
  Fact 0.0: A Jucy Lucy (sic), also spelled Juicy Lucy, is a cheeseburger.
  Fact 0.1: A Jucy Lucy has the cheese inside the meat patty instead of on top.
  Fact 0.2: A Jucy Lucy results in a melted core of cheese within the patty.
  Fact 0.3: Two bars in Minneapolis claim to be the inventor of the burger.
  Fact 0.4: Other bars and restaurants have created their own interpretations of the Jucy Lucy style.
Sentence 1: The Mississippi River is the chief river of the second - largest drainage system on the North American continent, second only to the Hudson Bay drainage system. Flowing entirely in the United States (although its drainage basin reaches into Canada), it rises in northern Minnesota and meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico. With its many tributaries, the Mississippi's watershed drains all or parts of 31 U.S. states and 2 Canadian provinces between the Rocky and Appalachian Mountains. The Mississippi ranks as the fourth - longest and fifteenth - largest river in the world by discharge. The river either borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
  Fact 1.0: The Mississippi River is the chief river of the second-largest drainage system on the North American continent.
  Fact 1.1: The Mississippi River's drainage system is second only to the Hudson Bay drainage system.
  Fact 1.2: The Mississippi River flows entirely in the United States.
  Fact 1.3: The Mississippi River's drainage basin reaches into Canada.
  Fact 1.4: The Mississippi River rises in northern Minnesota.
  Fact 1.5: The Mississippi River meanders slowly southwards for 2,320 miles (3,730 km) to the Mississippi River Delta at the Gulf of Mexico.
  Fact 1.6: The Mississippi River's watershed drains all or parts of 31 U.S. states.
  Fact 1.7: The Mississippi River's watershed drains all or parts of 2 Canadian provinces.
  Fact 1.8: The Mississippi River's watershed lies between the Rocky and Appalachian Mountains.
  Fact 1.9: The Mississippi River ranks as the fourth-longest river in the world.
  Fact 1.10: The Mississippi River ranks as the fifteenth-largest river in the world by discharge.
  Fact 1.11: The Mississippi River borders or passes through the states of Minnesota, Wisconsin, Iowa, Illinois, Missouri, Kentucky, Tennessee, Arkansas, Mississippi, and Louisiana.
Sentence 2: Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
  Fact 2.0: Minneapolis lies on both banks of the Mississippi River.
  Fact 2.1: Minneapolis lies just north of the confluence of the Mississippi River with the Minnesota River.
  Fact 2.2: Minneapolis adjoins Saint Paul, the state's capital.
  Fact 2.3: Minneapolis is abundantly rich in water.
  Fact 2.4: Minneapolis has 13 lakes.
  Fact 2.5: Minneapolis has wetlands, the Mississippi River, creeks and waterfalls.
  Fact 2.6: Many of Minneapolis's water features are connected by parkways in the Chain of Lakes and the Grand Rounds National Scenic Byway.
  Fact 2.7: Minneapolis was once the world's flour milling capital.
  Fact 2.8: Minneapolis was once a hub for timber.
  Fact 2.9: The city of Minneapolis and its surrounding region is the primary business center between Chicago and Seattle.
  Fact 2.10: As of 2018, Minneapolis was home to 6 Fortune 500 companies.
  Fact 2.11: As of 2018, the Twin Cities were the fifth-largest hub of major corporate headquarters in the United States.
  Fact 2.12: Minneapolis is an integral link to the global economy.
  Fact 2.13: Minneapolis is categorized as a global city.

Retrieved items:
<item 1>
Riverside Plaza
Riverside Plaza is a modernist and brutalist apartment complex designed by Ralph Rapson that opened in Minneapolis, Minnesota in 1973. Situated on the edge of
downtown Minneapolis in the Cedar-Riverside neighborhood, and next to both the University of Minnesota's West Bank and Augsburg University, the site contains
the 39-story McKnight Building, the tallest structure outside of the city's central business district. Initially known as Cedar Square West, exterior shots of
the complex were featured on television as the residence of Mary Richards in sixth and seventh seasons of "The Mary Tyler Moore Show".
</item 1>

<item 2>
Minneapolis
Minneapolis lies on both banks of the Mississippi River, just north of the river's confluence with the Minnesota River, and adjoins Saint Paul, the state's
capital. The city is abundantly rich in water, with 13 lakes, wetlands, the Mississippi River, creeks and waterfalls; many connected by parkways in the Chain of
Lakes and the Grand Rounds National Scenic Byway. It was once the world's flour milling capital and a hub for timber. The city and surrounding region is the
primary business center between Chicago and Seattle. As of 2018, Minneapolis was home to 6 Fortune 500 companies, and the Twin Cities were the fifth-largest hub
of major corporate headquarters in the United States. As an integral link to the global economy, Minneapolis is categorized as a global city.
</item 2>

<item 3>
Minneapolis BNSF Rail Bridge
Minneapolis BNSF Rail Bridge is a combination plate girder bridge and truss bridge that spans the main channel of the Mississippi River between downtown
Minneapolis, Minnesota and Nicollet Island in Minneapolis. It is located adjacent to the current Federal Reserve Bank of Minneapolis.
</item 3>

<item 4>
The Minikahda Club
The Minikahda Club is a golf club and course located in southwest Minneapolis, Minnesota, just west of Lake Calhoun. The course hosted the U.S. Open in 1916,
the U.S. Amateur in 1927, and the Walker Cup in 1957.
</item 4>

<item 5>
Jucy Lucy
A Jucy Lucy (sic) or Juicy Lucy is a cheeseburger that has the cheese inside the meat patty instead of on top, resulting in a melted core of cheese within the
patty. Two bars in Minneapolis claim to be the inventor of the burger, though other bars and restaurants have created their own interpretations on the style.
</item 5>

<item 6>
Minnehaha Creek
Minnehaha Creek is a 22-mile-long (35 km) tributary of the Mississippi River that flows east from Gray's Bay Dam on Lake Minnetonka through the suburban cities
of Minnetonka, Hopkins, Saint Louis Park, and Edina, and the city of Minneapolis. The creek flows over Minnehaha Falls in Minnehaha Park near its mouth at the
Mississippi River.
</item 6>

<item 7>
I-35W Mississippi River bridge
The I-35W Mississippi River bridge (officially known as Bridge 9340) was an eight-lane, steel truss arch bridge that carried Interstate 35W across the Saint
Anthony Falls of the Mississippi River in Minneapolis, Minnesota, United States. The bridge opened in 1967 and was Minnesota's third busiest, carrying 140,000
vehicles daily. It had a catastrophic failure during the evening rush hour on August 1, 2007, killing 13 people and injuring 145. The NTSB cited a design flaw
as the likely cause of the collapse, noting that a too-thin gusset plate ripped along a line of rivets, and additional weight on the bridge at the time
contributed to the catastrophic failure.
</item 7>

<item 8>
10th Avenue Bridge
The 10th Avenue Bridge crosses the Mississippi River near downtown Minneapolis, Minnesota and also in proximity to the University of Minnesota. The bridge was
formerly called the Cedar Avenue Bridge from days prior to the construction of the I-35W bridge when it connected to Cedar Ave. The bridge connects 10th Avenue
Southeast, on the east side of the Mississippi River to 19th Avenue South, on the west side. The bridge is considered the crowning achievement of Minneapolis
city engineer Kristoffer Olsen Oustad, who was one of four prominent Norwegian-American men who designed major structures in the region. It was added to the
National Register of Historic Places in 1989, and also marks the downstream boundary of the Saint Anthony Falls Historic District. During the days immediately
following the I-35W bridge collapse, the 10th Avenue Bridge was closed to traffic, then later reopened; it was one of the most used locations from which to view
the wreckage and the recovery efforts.
</item 8>

<item 9>
Saint Paul, Minnesota
Saint Paul (abbreviated St. Paul) is the capital and second-most populous city of the U.S. state of Minnesota. As of 2016, the city's estimated population was
304,442. Saint Paul is the county seat of Ramsey County, the smallest and most densely populated county in Minnesota. The city lies mostly on the east bank of
the Mississippi River in the area surrounding its point of confluence with the Minnesota River, and adjoins Minneapolis, the state's largest city. Known as the
``Twin Cities '', the two form the core of Minneapolis -- Saint Paul, the 16th - largest metropolitan area in the United States, with about 3.52 million
residents.
</item 9>

<item 10>
Minneapolis, Kansas
Minneapolis is a city in and the county seat of Ottawa County, Kansas, United States. As of the 2010 census, the city population was 2,032.
</item 10>
=== END ITEM id=856f640d1af878bd ===
