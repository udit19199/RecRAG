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

=== ITEM id=9fe39bbed1cc1b91 ===
Gold sentences and facts:
Sentence 0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
  Fact 0.0: The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure.
  Fact 0.1: The Senate's power to establish rules derives from Article One, Section 5 of the United States Constitution.
  Fact 0.2: Article One, Section 5 of the United States Constitution states: "Each House may determine the rules of its proceedings."
Sentence 1: The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
  Fact 1.0: The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents.
  Fact 1.1: Both of the 2 independents in the Senate caucus with the Democrats.
Sentence 2: Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy. This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as well as the second consecutive midterm election where party control of the said chamber changed hands. Notable freshmen included future Senators Cory Gardner, Todd Young, James Lankford, and Tim Scott, future Governor of Delaware John Carney, future Director of the Office of Management and Budget Mick Mulvaney, future Secretary of State Mike Pompeo, future Lieutenant Governor of Arkansas Tim Griffin, and future Louisiana Attorney General Jeff Landry.
  Fact 2.0: Republicans regained control of the chamber they had lost in the 2006 midterm elections.
  Fact 2.1: Republicans picked up a net total of 63 seats in the 2010 election.
  Fact 2.2: The 2010 election erased the gains Democrats made in 2006 and 2008.
  Fact 2.3: Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a party in a House midterm election since 1938.
  Fact 2.4: The 2010 election had the largest House swing since 1948.
  Fact 2.5: The 2010 election was the Republicans' largest gain in House seats since 1938.
  Fact 2.6: Republicans gained the most in New York state, where they picked up six seats.
  Fact 2.7: In New York, Republicans defeated five incumbents and won an open Democratic district.
  Fact 2.8: The heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
  Fact 2.9: 2010 was the third consecutive midterm election in a president's first term where the Republican Party made gains in the House of Representatives.
  Fact 2.10: 2010 was the second consecutive midterm election where party control of the House changed hands.
  Fact 2.11: Notable freshmen included future Senators Cory Gardner, Todd Young, James Lankford, and Tim Scott.
  Fact 2.12: Notable freshmen included future Governor of Delaware John Carney.
  Fact 2.13: Notable freshmen included future Director of the Office of Management and Budget Mick Mulvaney.
  Fact 2.14: Notable freshmen included future Secretary of State Mike Pompeo.
  Fact 2.15: Notable freshmen included future Lieutenant Governor of Arkansas Tim Griffin.
  Fact 2.16: Notable freshmen included future Louisiana Attorney General Jeff Landry.

Retrieved items:
<item 1>
Party leaders of the United States House of Representatives
Party leaders and whips of the United States House of Representatives, also known as floor leaders, are elected by their respective parties in a closed - door
caucus by secret ballot. With the Republicans holding a majority of seats and the Democrats holding a minority, the current leaders are: Majority Leader Kevin
McCarthy, Majority Whip Steve Scalise, Minority Leader Nancy Pelosi, and Minority Whip Steny Hoyer.
</item 1>

<item 2>
Tammany Hall
Tammany Hall, also known as the Society of St. Tammany, the Sons of St. Tammany, or the Columbian Order, was a New York City political organization founded in
1786 and incorporated on May 12, 1789, as the Tammany Society. It was the Democratic Party political machine that played a major role in controlling New York
City and New York State politics and helping immigrants, most notably the Irish, rise up in American politics from the 1790s to the 1960s. It typically
controlled Democratic Party nominations and political patronage in Manhattan from the mayoral victory of Fernando Wood in 1854 and used its patronage resources
to build a loyal, well - rewarded core of district and precinct leaders; after 1850 the great majority were Irish Catholics.
</item 2>

<item 3>
Treaty of Versailles
After the Versailles conference, Democratic President Woodrow Wilson claimed that ``at last the world knows America as the savior of the world! ''However, the
Republican Party, led by Henry Cabot Lodge, controlled the US Senate after the election of 1918, and the senators were divided into multiple positions on the
Versailles question. It proved possible to build a majority coalition, but impossible to build a two - thirds coalition that was needed to pass a treaty.
</item 3>

<item 4>
Dwight D. Eisenhower
As the 1954 congressional elections approached, and it became evident that the Republicans were in danger of losing their thin majority in both houses,
Eisenhower was among those blaming the Old Guard for the losses, and took up the charge to stop suspected efforts by the right wing to take control of the GOP.
Eisenhower then articulated his position as a moderate, progressive Republican: "I have just one purpose ... and that is to build up a strong progressive
Republican Party in this country. If the right wing wants a fight, they are going to get it ... before I end up, either this Republican Party will reflect
progressivism or I won't be with them anymore."
</item 4>

<item 5>
Elections in the United States
The United States has a presidential system of government, which means that the executive and legislature are elected separately. Article One of the United
States Constitution requires that any election for the U.S. President must occur on a single day throughout the country; elections for Congressional offices,
however, can be held at different times. Congressional and presidential elections take place simultaneously every four years, and the intervening Congressional
elections, which take place every two years, are called Midterm elections.
</item 5>

<item 6>
Appropriation bill
According to the Origination Clause of the United States Constitution, all bills for raising revenue, generally tax bills, must originate in the House of
Representatives, similar to the Westminster system requirement that all money bills originate in the lower house. Traditionally, though, appropriation bills
also originate in the House of Representatives. House appropriations bills begin with ``H.R. '', meaning`` House of Representatives''. In reference to revenue
bills, the Constitution also states that the ``Senate may propose or concur with Amendments as on other Bills. ''As with revenue bills, the Senate and House
each drafts and considers its own appropriation bill. The Senate then`` cuts - and - pastes,'' substituting the language of its version of a particular
appropriation bill for the language of the House bill, then agrees to the bill as amended.
</item 6>

<item 7>
Article One of the United States Constitution
Supreme Court has often reaffirmed Congress's exclusive hold on this power (e.g. Burns v. Wilson, 346 U.S. 137 (1953)). Congress used this power twice soon
after World War II with the enactment of two statutes: the Uniform Code of Military Justice to improve the quality and fairness of courts martial and military
justice, and the Federal Tort Claims Act which among other rights had allowed military service persons to sue for damages until the U.S. Supreme Court repealed
that section of the statute in a divisive series of cases, known collectively as the Feres Doctrine.
</item 7>

<item 8>
Minority governments in Canada
In Canada's parliamentary system of responsible government, minority governments occur when no party has a majority of seats in the legislature. Typically, but
not necessarily, the party with a plurality of seats forms the government. In a minority situation, governments must rely on the support of other parties to
stay in power, providing less stability than a majority government. In Canada, political parties rarely form official coalition governments to form a majority.
</item 8>

<item 9>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 9>

<item 10>
Speaker of the United States House of Representatives
The Speaker of the House is the presiding officer of the United States House of Representatives. The office was established in 1789 by Article I, Section 2 of
the United States Constitution. The Speaker is the political and parliamentary leader of the House of Representatives, and is simultaneously the House's
presiding officer, de facto leader of the body's majority party, and the institution's administrative head. Speakers also perform various other administrative
and procedural functions. Given these several roles and responsibilities, the Speaker usually does not personally preside over debates. That duty is instead
delegated to members of the House from the majority party. Neither does the Speaker regularly participate in floor debates nor vote.
</item 10>

<item 11>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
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
Charles E. Jefferson
Charles E. Jefferson is a former Democratic member of the Illinois House of Representatives, who represented the 67th District from April 2001 to July 2014. He
served as Assistant Majority Leader. He resigned from the Illinois House of Representatives July 1, 2014. He was a member of the Winnebago County Board prior to
serving as a State Representative.
</item 13>

<item 14>
Tyranny of the majority
Tyranny of the majority (or tyranny of the masses) refers to an inherent weakness of majority rule in which the majority of an electorate can and does place its
own interests above, and at the expense of, those in the minority. This results in oppression of minority groups comparable to that of a tyrant or despot,
argued John Stuart Mill in his famous 1859 book On Liberty.
</item 14>

<item 15>
1936 United States presidential election
Roosevelt won in a landslide, carrying 46 of the 48 states and bringing in many additional Democratic members of Congress. After Lyndon B. Johnson's 61.1
percent share of the popular vote in 1964, Roosevelt's 60.8 percent is the second - largest percentage in U.S. history since the nearly unopposed election of
James Monroe in 1820, and his 98.5% of the electoral vote is the highest in two - party competition. Roosevelt won the largest number of electoral votes ever
recorded at that time, so far only surpassed by Ronald Reagan in 1984, when seven more electoral votes were available to contest. Garner won the highest
percentage of the electoral vote of any vice president. Landon became the second official major - party candidate since the current system was established to
win fewer than ten electoral votes by tying William Howard Taft, who won eight votes in his unsuccessful re-election campaign in 1912. No major - party
candidate has won so few electoral votes since this election. The closest anyone has come was Reagan's 1984 opponent Walter Mondale, who won only thirteen
electoral votes.
</item 15>

<item 16>
Twelfth Amendment to the United States Constitution
The person having the greatest number of votes as Vice-President, shall be the Vice-President, if such number be a majority of the whole number of Electors
appointed, and if no person have a majority, then from the two highest numbers on the list, the Senate shall choose the Vice-President; a quorum for the purpose
shall consist of two - thirds of the whole number of Senators, and a majority of the whole number shall be necessary to a choice. But no person constitutionally
ineligible to the office of President shall be eligible to that of Vice-President of the United States.
</item 16>

<item 17>
Powers of the United States Congress
The Constitution also gives Congress an important role in national defense, including the exclusive power to declare war, to raise and maintain the armed
forces, and to make rules for the military. Some critics charge that the executive branch has usurped Congress's Constitutionally - defined task of declaring
war. While historically presidents initiated the process for going to war, they asked for and received formal war declarations from Congress for the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I, and World War II, although President Theodore Roosevelt's military move into Panama
in 1903 did not get Congressional assent. Presidents have initiated war without Congressional war declarations; Truman called the Korean War a ``police action
''and the Vietnam War lasted over a decade without a declaration of war. In 1970, Time magazine noted:`` All told, it has been calculated, U.S. presidents have
ordered troops into position or action without a formal congressional declaration a total of 149 times'' before 1970.
</item 17>

<item 18>
44th United States Congress
The Forty-fourth United States Congress was a meeting of the legislative branch of the United States federal government, consisting of the United States Senate
and the United States House of Representatives. It met in Washington, D.C. from March 4, 1875, to March 4, 1877, during the seventh and eighth years of Ulysses
S. Grant's presidency. The apportionment of seats in the House of Representatives was based on the Ninth Census of the United States in 1870. For the first time
since the American Civil War, the House had a Democratic majority. The Senate maintained a Republican majority.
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
Majority leader
In the United States House of Representatives, the majority leader is elected by U.S. Congressmen in the political party holding the largest number of seats in
the House. While the responsibilities vary depending upon the political climate, the Majority Leader of the United States House of Representatives typically
sets the floor agenda and oversees the committee chairmen.
</item 20>

<item 21>
Continuing resolution
Between fiscal year 1977 and fiscal year 2015, Congress only passed all twelve regular appropriations bills on time in four years - fiscal years 1977, 1989,
1995, and 1997.
</item 21>

<item 22>
African-American candidates for President of the United States
Major party, African American candidates for President of the United States could not run in primaries until nearly the third quarter of the 20th century, after
the passage of the Civil Rights Act (1964) and Voting Rights Act (1965) opened up political participation to blacks in the South. Also, party changes to give
more weight to candidates' performance in primaries, rather than to party leaders' negotiation in secret, opened up the fields. In 2008, Senator Barack Obama
was elected the 44th president of the United States, the first African American to win the office.
</item 22>

<item 23>
Hung parliament
Since the elections of 1929, there have been three general elections that resulted in hung parliaments in the UK.  The first was the election in February 1974,
and the ensuing parliament lasted only until October. The second was the May 2010 election, the result of which was a hung parliament with the Conservative
party as the largest single party. The results for the 3 main parties were: Conservatives 306, Labour 258, Liberal Democrats 57. The third one resulted from the
snap election held in June 2017 that had been called for by Theresa May in order to strengthen her majority heading into Brexit negotiations later in 2017.
However, this election backfired on May and her Conservative Party, resulting in a hung parliament after the snap election.The formation of the coalition
resulting from the 2010 election led to the Fixed-term Parliaments Act 2011, which instituted fixed five-year Parliaments and transferred the power to call
early elections from the Prime Minister to Parliament itself.
</item 23>

<item 24>
Tanzania
The U.S. Senate passed a reform bill in May 2010, following the House which passed a bill in December 2009. These bills must now be reconciled. The New York
Times provided a comparative summary of the features of the two bills, which address to varying extent the principles enumerated by the Obama administration.
For instance, the Volcker Rule against proprietary trading is not part of the legislation, though in the Senate bill regulators have the discretion but not the
obligation to prohibit these trades.
</item 24>

<item 25>
Political party
Political parties, still called factions by some, especially those in the governmental apparatus, are lobbied vigorously by organizations, businesses and
special interest groups such as trade unions. Money and gifts-in-kind to a party, or its leading members, may be offered as incentives. Such donations are the
traditional source of funding for all right-of-centre cadre parties. Starting in the late 19th century these parties were opposed by the newly founded
left-of-centre workers' parties. They started a new party type, the mass membership party, and a new source of political fundraising, membership dues.
</item 25>

<item 26>
Georgia General Assembly
The Georgia General Assembly began as a unicameral body in 1777 but changed to a bicameral legislature in 1789. It is now made up of a Senate (the upper house)
and a House of Representatives (the lower house). The Senate has 56 members while the House of Representatives has 180. Members from each body serve for two
years, but have no limit to the number of times they can be re-elected. Both senators and representatives are elected from their constituents' districts.
</item 26>

<item 27>
Party leaders of the United States House of Representatives
The style and role of any minority leader is influenced by a variety of elements, including personality and contextual factors, such as the size and cohesion of
the minority party, whether his or her party controls the White House, the general political climate in the House, and the controversy that is sometimes
associated with the legislative agenda. Despite the variability of these factors, there are a number of institutional obligations associated with this position.
Many of these assignments or roles are spelled out in the House rule book. Others have devolved upon the position in other ways. To be sure, the minority leader
is provided with extra staff resources—beyond those accorded him or her as a Representative—to assist in carrying out diverse leadership functions. Worth
emphasis is that there are limits on the institutional role of the minority leader, because the majority party exercises disproportionate influence over the
agenda, partisan ratios on committees, staff resources, administrative operations, and the day-to-day schedule and management of floor activities.
</item 27>

<item 28>
Szlachta
On 3 May 1505 King Alexander I Jagiellon granted the Act of "Nihil novi nisi commune consensu" (Latin: "I accept nothing new except by common consent"). This
forbade the king to pass any new law without the consent of the representatives of the nobility, in Sejm and Senat assembled, and thus greatly strengthened the
nobility's political position. Basically, this act transferred legislative power from the king to the Sejm. This date commonly marks the beginning of the First
Rzeczpospolita, the period of a szlachta-run "Commonwealth".
</item 28>

<item 29>
Idaho's at-large congressional district
From its admittance as a state in 1890 to 1913 Idaho was represented in the United States House of Representatives by one at-large representative. After the
1910 census Idaho was awarded a second seat starting with the 63rd Congress in 1913. However both seats continued to be elected at-large on a general ticket
until the election of 1918. Since that year the state has allocated two districts for its representatives.
</item 29>

<item 30>
2018 United States elections
2018 elections in the United States will be held on Tuesday, November 6, 2018, except for certain special elections. All these races, regardless if it is for a
federal, state, or local office, are being administered by the individual state and local governments instead of at the national or federal level. These midterm
elections will take place in the middle of Republican President Donald Trump's first term. All 435 seats in the United States House of Representatives and 35 of
the 100 seats in the United States Senate will be contested. In addition, 39 state and territorial governorships as well as numerous other state and local
elections will also be contested.
</item 30>

<item 31>
United States budget process
There is no obligation for either or both houses of Congress to pass a budget resolution. There may not be a resolution every year; if none is established, the
previous year's resolution remains in force. For example, the Senate has not passed a budget resolution for FY2011, FY2012, or FY2013, and passed the FY2014
budget resolution on March 23, 2013, 23 days before the April 15 deadline set by the No Budget, No Pay Act of 2013. This was the first budget resolution passed
by the Senate since a FY2010 budget passed on April 29, 2009. The House and Senate may propose a budget independently of the President's budget. For example,
for the 2014 budget process, the House prepared its budget proposal on March 21 and the Senate proposed a budget on March 23, while the President's budget was
not submitted until April 10.
</item 31>

<item 32>
Founding Fathers of the United States
The newly founded country of the United States had to create a new government to replace the British Parliament. The U.S. adopted the Articles of Confederation,
a declaration that established a national government with a one - house legislature. Its ratification by all thirteen colonies gave the second Congress a new
name: the Congress of the Confederation, which met from 1781 to 1789. The Constitutional Convention took place during the summer of 1787, in Philadelphia.
Although the Convention was called to revise the Articles of Confederation, the intention from the outset for some including James Madison and Alexander
Hamilton was to create a new frame of government rather than amending the existing one. The delegates elected George Washington to preside over the Convention.
The result of the Convention was the United States Constitution and the replacement of the Continental Congress with the United States Congress.
</item 32>

<item 33>
Louisiana Purchase
The Kingdom of France controlled the Louisiana territory from 1699 until it was ceded to Spain in 1762. In 1800, Napoleon, then the First Consul of the French
Republic, hoping to re-establish an empire in North America, regained ownership of Louisiana. However, France's failure to put down the revolt in Saint -
Domingue, coupled with the prospect of renewed warfare with the United Kingdom, prompted Napoleon to sell Louisiana to the United States to fund his military.
The Americans originally sought to purchase only the port city of New Orleans and its adjacent coastal lands, but quickly accepted the bargain. The Louisiana
Purchase occurred during the term of the third President of the United States, Thomas Jefferson. Before the purchase was finalized, the decision faced
Federalist Party opposition; they argued that it was unconstitutional to acquire any territory. Jefferson agreed that the U.S. Constitution did not contain
explicit provisions for acquiring territory, but he asserted that his constitutional power to negotiate treaties was sufficient.
</item 33>

<item 34>
Political party
At the same time, the political party reached its modern form, with a membership disciplined through the use of a party whip and the implementation of efficient
structures of control. The Home Rule League Party, campaigning for Home Rule for Ireland in the British Parliament was fundamentally changed by the great Irish
political leader Charles Stewart Parnell in the 1880s. In 1882, he changed his party's name to the Irish Parliamentary Party and created a well-organized grass
roots structure, introducing membership to replace "ad hoc" informal groupings. He created a new selection procedure to ensure the professional selection of
party candidates committed to taking their seats, and in 1884 he imposed a firm 'party pledge' which obliged MPs to vote as a bloc in parliament on all
occasions. The creation of a strict party whip and a formal party structure was unique at the time. His party's efficient structure and control contrasted with
the loose rules and flexible informality found in the main British parties; – they soon came to model themselves on the Parnellite model.
</item 34>

<item 35>
Article One of the United States Constitution
Congress has several powers related to war and the armed forces. Under the War Powers Clause, only Congress may declare war, but in several cases it has,
without declaring war, granted the President the authority to engage in military conflicts. Five wars have been declared in United States' history: the War of
1812, the Mexican -- American War, the Spanish -- American War, World War I and World War II. Some historians argue that the legal doctrines and legislation
passed during the operations against Pancho Villa constitute a sixth declaration of war. Congress may grant letters of marque and reprisal. Congress may
establish and support the armed forces, but no appropriation made for the support of the army may be used for more than two years. This provision was inserted
because the Framers feared the establishment of a standing army, beyond civilian control, during peacetime. Congress may regulate or call forth the state
militias, but the states retain the authority to appoint officers and train personnel. Congress also has exclusive power to make rules and regulations governing
the land and naval forces. Although the executive branch and the Pentagon have asserted an ever - increasing measure of involvement in this process, the U.S.
</item 35>

<item 36>
2002 United States House of Representatives elections
The Elections for the United States House of Representatives on 5 November 2002 was in the middle of President George W. Bush's first term. Although it was a
midterm election, the Republican Party gained a net eight seats, solidifying their majority. Together with gains made in the Senate, it was one of the few
mid-term elections that the party in control of the White House increased their number of seats in the House (the other such mid-term elections were in 1934 and
1998).
</item 36>

<item 37>
United States House of Representatives
The composition of the House is established by Article One of the United States Constitution. The House is composed of Representatives who sit in congressional
districts that are allocated to each of the 50 states on a basis of population as measured by the U.S. Census, with each district entitled to one
representative. Since its inception in 1789, all Representatives have been directly elected. The total number of voting representatives is fixed by law at 435.
As of the 2010 Census, the largest delegation is that of California, with fifty - three representatives. Seven states have the smallest delegation possible, a
single representative: Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
</item 37>

<item 38>
Multiracial Americans
Racial discrimination continued to be enacted in new laws in the 20th century, for instance the one-drop rule was enacted in Virginia's 1924 Racial Integrity
Law and in other southern states, in part influenced by the popularity of eugenics and ideas of racial purity. People buried fading memories that many whites
had multiracial ancestry. Many families were multiracial. Similar laws had been proposed but not passed in the late nineteenth century in South Carolina and
Virginia, for instance. After regaining political power in Southern states by disenfranchising blacks, white Democrats passed laws to impose Jim Crow and racial
segregation to restore white supremacy. They maintained these until forced to change in the 1960s and after by enforcement of federal legislation authorizing
oversight of practices to protect the constitutional rights of African Americans and other minority citizens.
</item 38>

<item 39>
United States House of Representatives
As of December 2014, the annual salary of each Representative is $174,000. The Speaker of the House and the Majority and Minority Leaders earn more: $223,500
for the Speaker and $193,400 for their party leaders (the same as Senate leaders). A cost - of - living - adjustment (COLA) increase takes effect annually
unless Congress votes to not accept it. Congress sets members' salaries; however, the Twenty - seventh Amendment to the United States Constitution prohibits a
change in salary (but not COLA) from taking effect until after the next election of the whole House. Representatives are eligible for retirement benefits after
serving for five years. Outside pay is limited to 15% of congressional pay, and certain types of income involving a fiduciary responsibility or personal
endorsement are prohibited.
</item 39>

<item 40>
Affirmative action in the United States
To accommodate the ruling in Hopwood v. Texas banning any use of race in school admissions, the State of Texas passed a law guaranteeing entry to any state
university if a student finished in the top 10% of their graduating class. Florida and California have also replaced racial quotas with class rank and other
criteria. Class rank tends to benefit top students at less competitive high schools, to the detriment of students at more competitive high schools. This effect,
however, may be intentional since less-funded, less competitive schools are more likely to be schools where minority enrollment is high. Critics argue that
class rank is more a measure of one's peers than of one's self. The top 10% rule adds racial diversity only because schools are still highly racially segregated
because of residential patterns. The class rank rule has the same consequence as traditional affirmative action: opening schools to students who would otherwise
not be admitted had the given school used a holistic, merit-based approach. From 1996 to 1998, Texas had merit-based admission to its state universities, and
minority enrollment dropped. The state's adoption of the "top 10 percent" rule returned minority enrollment to pre-1996 levels.
</item 40>

<item 41>
Origination Clause
The Origination Clause, sometimes called the Revenue Clause, is part of Article I of the United States Constitution. This clause says that all bills for raising
revenue must start in the House of Representatives, but the Senate may propose or concur with amendments as in the case of other bills.
</item 41>

<item 42>
House of Representatives (Nigeria)
The current House of Representatives, formed following elections held in April 2015, has a total of 360 members who are elected in single - member
constituencies using the simple majority (or first - past - the - post) system. Members serve four - year terms. The Speaker of the Nigerian House of
Representatives is the presiding officer of the house.
</item 42>

<item 43>
Party leaders of the United States House of Representatives
In addition, the minority leader has a number of other institutional functions. For instance, the minority leader is sometimes statutorily authorized to appoint
individuals to certain federal entities; he or she and the majority leader each name three Members to serve as Private Calendar objectors; he or she is
consulted with respect to reconvening the House per the usual formulation of conditional concurrent adjournment resolutions; he or she is a traditional member
of the House Office Building Commission; he or she is a member of the United States Capitol Preservation Commission; and he or she may, after consultation with
the Speaker, convene an early organizational party caucus or conference. Informally, the minority leader maintains ties with majority party leaders to learn
about the schedule and other House matters and forges agreements or understandings with them insofar as feasible.
</item 43>

<item 44>
Party leaders of the United States House of Representatives
The current Minority Leader Nancy Pelosi, of the United States House of Representatives serves as floor leader of the opposition party, and is the counterpart
to the Majority Leader. Unlike the Majority Leader, the Minority Leader is on the ballot for Speaker of the House during the convening of the Congress. If the
Minority Leader's party takes control of the House, and the party officers are all re-elected to their seats, the Minority Leader is usually the party's top
choice for Speaker for the next Congress, while the Minority Whip is typically in line to become Majority Leader. The Minority Leader usually meets with the
Majority Leader and the Speaker to discuss agreements on controversial issues.
</item 44>

<item 45>
Twenty-fifth Amendment to the United States Constitution
On July 21, 2007, President Bush again invoked Section 3 in response to having to undergo a colonoscopy, temporarily transferring his powers to Vice President
Cheney. President Bush invoked Section 3 at 7: 16 a.m. EDT. He reclaimed his powers at 9: 21 a.m. EDT. As happened in 2002, Bush specifically cited Section 3
when he transferred the Presidential powers to the Vice President and when he reclaimed those powers.
</item 45>

<item 46>
Filibuster in the United States Senate
A filibuster in the United States Senate is a dilatory or obstructive tactic used in the United States Senate to prevent a measure from being brought to a vote.
The most common form of filibuster occurs when one or more senators attempts to delay or block a vote on a bill by extending debate on the measure. The Senate
rules permit a senator, or a series of senators, to speak for as long as they wish, and on any topic they choose, unless ``three - fifths of the Senators duly
chosen and sworn ''(usually 60 out of 100) bring the debate to a close by invoking cloture under Senate Rule XXII.
</item 46>

<item 47>
Alabama's congressional districts
Alabama is currently divided into 7 congressional districts, each represented by a member of the United States House of Representatives. After the 2010 Census,
the number of Alabama's seats remained unchanged.
</item 47>

<item 48>
Political party
More commonly, in cases where there are three or more parties, no one party is likely to gain power alone, and parties work with each other to form coalition
governments. This has been an emerging trend in the politics of the Republic of Ireland since the 1980s and is almost always the case in Germany on national and
state level, and in most constituencies at the communal level. Furthermore, since the forming of the Republic of Iceland there has never been a government not
led by a coalition (usually of the Independence Party and one other (often the Social Democratic Alliance). A similar situation exists in the Republic of
Ireland; since 1989, no one party has held power on its own. Since then, numerous coalition governments have been formed. These coalitions have been exclusively
led by one of either Fianna Fáil or Fine Gael. Political change is often easier with a coalition government than in one-party or two-party dominant
systems.[dubious – discuss] If factions in a two-party system are in fundamental disagreement on policy goals, or even principles, they can be slow to make
policy changes, which appears to be the case now in the U.S. with power split between Democrats and Republicans.
</item 48>

<item 49>
Green Party of the United States
Green Party of the United States Chairperson Green National Committee Founded April 2001; 17 years ago (2001 - 04) Split from Greens / Green Party USA Preceded
by Citizens Party Association of State Green Parties Headquarters 6411 Orchard Avenue, Suite 101, Takoma Park, Maryland 20912 Newspaper Green Pages Youth wing
Young Greens Women's wing National Women's Caucus LGBT wing Lavender Greens Latinx wing Latinx Caucus Black wing Black Caucus Ideology Anti-capitalism
Eco-socialism Green politics Political position Left - wing International affiliation Global Greens Continental affiliation Federation of the Green Parties of
the Americas Colors Green Seats in the Senate 0 / 100 Seats in the House 0 / 435 Governorships 0 / 50 State Upper House Seats 0 / 1,972 State Lower House Seats
2 / 5,411 Territorial Governorships 0 / 6 Territorial Upper Chamber Seats 0 / 97 Territorial Lower Chamber Seats 0 / 91 Other elected offices 156 (2018) Website
gp.org Politics of United States Political parties Elections
</item 49>

<item 50>
Senate of Pakistan
First convened in 1973, the Senate's composition and powers are established by the Article 59 of the Constitution of Pakistan. Each province of Pakistan are
represented by fourteen senators and eight senators from the tribal areas regardless of population, who serve staggered six-year terms. The Senate secretariat
is located in the east wing of the Parliament Building; the National Assembly convenes in the west wing of the same building.
</item 50>

<item 51>
111th United States Congress
The One Hundred Eleventh United States Congress was a meeting of the legislative branch of the United States federal government from January 3, 2009, until
January 3, 2011. It began during the last two weeks of the George W. Bush administration, with the remainder spanning the first two years of Barack Obama's
presidency. It was composed of the Senate and the House of Representatives. The apportionment of seats in the House was based on the 2000 U.S. Census. In the
November 4, 2008, elections, the Democratic Party increased its majorities in both chambers, giving President Obama a Democratic majority in the legislature for
the first two years of his presidency. A new delegate seat was created for the Northern Mariana Islands. The 111th Congress had the most experienced members in
history: at the start of the 111th Congress, the average member of the House had served 10.3 years, while the average Senator had served 13.4 years. This
Congress has been considered one of the most productive Congresses in history in terms of legislation passed since the 89th Congress, during Lyndon B. Johnson's
Great Society.
</item 51>

<item 52>
Party leaders of the United States House of Representatives
Starting with Republican Nicholas Longworth in 1925, and continued through the Democrats' control of the House from 1931 to 1995, save for Republican majorities
in 1947–49 and 1953–55, all majority leaders have directly ascended to the Speakership brought upon by the retirement of the incumbent. The only exceptions
during this period were Charles A. Halleck who became Republican House leader and Minority Leader from 1959 to 1965, Hale Boggs who died in a plane crash, and
Dick Gephardt who became the Democrats' House leader but as Minority Leader since his party lost control in the 1994 midterm elections. Since 1995, the only
Majority Leader to become Speaker is John Boehner, though indirectly as his party lost control in the 2006 midterms elections. He subsequently served as
Republican House leader and Minority Leader from 2007 to 2011 and then was elected Speaker when the House reconvened in 2011.
</item 52>

<item 53>
Debbie Wasserman Schultz
Deborah Wasserman Schultz (; born September 27, 1966) is an American politician serving as the U.S. Representative for Florida's 23rd congressional district,
first elected to Congress in 2004. A Democrat, she is a past Chair of the Democratic National Committee.
</item 53>

<item 54>
New Deal
By 1936, the term ``liberal ''typically was used for supporters of the New Deal and`` conservative'' for its opponents. From 1934 to 1938, Roosevelt was
assisted in his endeavors by a ``pro-spender ''majority in Congress (drawn from two - party, competitive, non-machine, progressive and left party districts). In
the 1938 midterm election, Roosevelt and his liberal supporters lost control of Congress to the bipartisan conservative coalition. Many historians distinguish
between a`` First New Deal'' (1933 -- 1934) and a ``Second New Deal ''(1935 -- 1938), with the second one more liberal and more controversial.
</item 54>

<item 55>
Montana
However, at the state level, the pattern of split ticket voting and divided government holds. Democrats currently hold one of the state's U.S. Senate seats, as
well as four of the five statewide offices (Governor, Superintendent of Public Instruction, Secretary of State and State Auditor). The lone congressional
district has been Republican since 1996 and in 2014 Steve Daines won one of the state's Senate seats for the GOP. The Legislative branch had split party control
between the house and senate most years between 2004 and 2010, when the mid-term elections returned both branches to Republican control. The state Senate is, as
of 2015, controlled by the Republicans 29 to 21, and the State House of Representatives at 59 to 41.
</item 55>

<item 56>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 56>

<item 57>
John Kerry
Kerry established a separate political action committee, Keeping America's Promise, which declared as its mandate "A Democratic Congress will restore
accountability to Washington and help change a disastrous course in Iraq", and raised money and channeled contributions to Democratic candidates in state and
federal races. Through Keeping America's Promise in 2005, Kerry raised over $5.5 million for other Democrats up and down the ballot. Through his campaign
account and his political action committee, the Kerry campaign operation generated more than $10 million for various party committees and 179 candidates for the
U.S. House, Senate, state and local offices in 42 states focusing on the midterm elections during the 2006 election cycle. "Cumulatively, John Kerry has done as
much if not more than any other individual senator", Hassan Nemazee, the national finance chairman of the DSCC said.
</item 57>

<item 58>
Powers of the United States Congress
In 1993, one writer noted ``Congress's war power has become the most flagrantly disregarded provision in the Constitution, ''and that the`` real erosion (of
Congressional authority to declare war) began after World War II.'' President George H.W. Bush claimed he could begin Operation Desert Storm and launch a
``deliberate, unhurried, post -- Cold War decision to start a war ''without Congressional approval. Critics charge that President George W. Bush largely
initiated the Iraq War with little debate in Congress or consultation with Congress, despite a Congressional vote on military force authorization. Disagreement
about the extent of congressional versus presidential power regarding war has been present periodically throughout the nation's history.
</item 58>

<item 59>
1979 Japanese general election
Results of the 1979 general election in Japan for the House of Representatives. A total of 511 seats were contested:
</item 59>

<item 60>
Political party
with power split between Democrats and Republicans. Still coalition governments struggle, sometimes for years, to change policy and often fail altogether, post
World War II France and Italy being prime examples. When one party in a two-party system controls all elective branches, however, policy changes can be both
swift and significant. Democrats Woodrow Wilson, Franklin Roosevelt and Lyndon Johnson were beneficiaries of such fortuitous circumstances, as were Republicans
as far removed in time as Abraham Lincoln and Ronald Reagan. Barack Obama briefly had such an advantage between 2009 and 2011.
</item 60>

<item 61>
1824 United States presidential election
The United States presidential election of 1824 was the tenth quadrennial presidential election, held from Tuesday, October 26, to Thursday, December 2, 1824.
John Quincy Adams was elected President on February 9, 1825. The election was the only one in history to be decided by the House of Representatives under the
provisions of the Twelfth Amendment to the United States Constitution after no candidate secured a majority of the electoral vote. It was also the first U.S.
presidential election where the popular vote was recorded, and the only presidential election in which the candidate who received a plurality of electoral votes
(Andrew Jackson) did not become President, a source of great bitterness for Jackson and his supporters, who proclaimed the election of Adams a corrupt bargain.
</item 61>

<item 62>
African Americans in the United States Congress
As a result of these measures, blacks acquired the right to vote across the Southern states. In several states (notably Mississippi and South Carolina), blacks
were the majority of the population. By forming coalitions with pro-Union whites, Republicans took control of the state legislatures. At the time, state
legislatures elected the members of the US Senate. During Reconstruction, only the state legislature of Mississippi elected any black senators. On February 25,
1870, Hiram Rhodes Revels was seated as the first black member of the Senate, while Blanche Bruce, also of Mississippi, seated in 1875, was the second. Revels
was the first black member of the Congress overall.
</item 62>

<item 63>
Connecticut Senate
The Connecticut State Senate is the upper house of the Connecticut General Assembly, the state legislature of the US state of Connecticut. The state senate
comprises 36 members, each representing a district with around 99,280 inhabitants. Senators are elected to two-year terms without term limits. The Connecticut
State Senate is one of 14 state legislative upper houses whose members serve two-year terms; four-year terms are more common.
</item 63>

<item 64>
Party leaders of the United States Senate
The Senate is currently composed of 51 Republicans, 47 Democrats, and 2 independents, both of whom caucus with the Democrats.
</item 64>

<item 65>
2008 United States Senate elections
Going into these elections, the Senate consisted of 49 Democrats, 49 Republicans, and two Independents who caucused with the Democrats, giving the Democratic
caucus the slightest 51 - 49 majority. Of the seats up for election in 2008, 23 were held by Republicans and 12 by Democrats. The Republicans, who openly
conceded early on that they would n't be able to regain the majority in 2008, lost eight seats. This election was the second cycle in a row in which no seats
switched from Democratic to Republican. In addition, this was the largest Democratic Senate gain since 1986, when they also won eight seats. These elections
marked the first time since 1964 in which a Democratic presidential candidate won the White House with Senate coattails. Finally, 2008 was the first
presidential election year since 1948 in which Senate Class 2 saw net gains for the winning presidential candidate's party.
</item 65>

<item 66>
Marriage Protection Act
The Marriage Protection Act (MPA) was a bill introduced in the United States Congress in 2003 to amend the federal judicial code to deny federal courts
jurisdiction to hear or decide any question pertaining to the interpretation of the Defense of Marriage Act (DOMA) or the MPA itself. Introduced as during the
108th Congress, the Republican-controlled House passed it in 2004, but it did not pass the Senate.
</item 66>

<item 67>
Democratic Party of Oregon
The Democratic Party of Oregon, based in Portland, is the official Oregon affiliate of the United States Democratic Party. It is recognized by the state of
Oregon as a major political party, along with the Oregon Republican Party. The State Central Committee, made up of two delegates elected from each of Oregon's
36 counties and one additional delegate for every 15,000 registered Democrats, is the main authoritative body of the party. After Oregon was admitted into the
Union in 1859, the Democratic party controlled the state. Oregon elected twice as many Democrats as Republicans between 1859 and 1879 in statewide elections for
governor, secretary of state, state treasurer, and congressmen. The party holds 38 members in the State House that has 60 representatives total, and 18 members
in the State Senate, out of 30 delegates total. The party also holds the Governor's office (Kate Brown), Attorney General (Ellen Rosenblum), Labor Commissioner
(Val Hoyle), and State Treasurer (Tobias Read). The Democrats also have both U.S senate positions in their state and send four of the five U.S House
representatives from Oregon to D.C.
</item 67>

<item 68>
2010 United States House of Representatives elections
Republicans regained control of the chamber they had lost in the 2006 midterm elections, picking up a net total of 63 seats and erasing the gains Democrats made
in 2006 and 2008. Although the sitting U.S. President's party usually loses seats in a midterm election, the 2010 election resulted in the highest loss of a
party in a House midterm election since 1938, and the largest House swing since 1948. This also happened to be the Republicans' largest gain in House seats
since 1938. Republicans gained the most in New York state where they picked up six seats, defeating five incumbents and winning an open Democratic district. The
heavy Democratic Party losses were attributed to anger with President Obama, opposition to the Affordable Care Act, large budget deficits and the weak economy.
This was also the third consecutive midterm election in a president's first term where the Republican Party has made gains in the House of Representatives, as
well as the second consecutive midterm election where party control of the said chamber changed hands.
</item 68>

<item 69>
2010 United States House of Representatives elections
Notable freshmen included future Senators Cory Gardner, Todd Young, James Lankford, and Tim Scott, future Governor of Delaware John Carney, future Director of
the Office of Management and Budget Mick Mulvaney, future Secretary of State Mike Pompeo, future Lieutenant Governor of Arkansas Tim Griffin, and future
Louisiana Attorney General Jeff Landry.
</item 69>

<item 70>
North Carolina
In 2012, the state elected a Republican Governor (Pat McCrory) and Lieutenant Governor (Dan Forest) for the first time in more than two decades, while also
giving the Republicans veto-proof majorities in both the State House of Representatives and the State Senate. Several U.S. House of Representatives seats also
flipped control, with the Republicans holding nine seats to the Democrats' four. In the 2014 mid-term elections, Republican David Rouzer won the state's Seventh
Congressional District seat, increasing the congressional delegation party split to 10-3 in favor of the GOP.
</item 70>

<item 71>
Speaker of the New Zealand House of Representatives
In New Zealand, the Speaker of the House of Representatives (Māori: Te Mana Whakawā o te Whare) is the individual who chairs the country's legislative body, the
New Zealand House of Representatives. The individual who holds the position is elected by members of the House from among their number in the first session
after each general election. The current Speaker is Trevor Mallard, who was initially elected on 7 November 2017.
</item 71>

<item 72>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 72>

<item 73>
President of the Senate
The Vice President of the United States is assigned the responsibility of presiding over the Senate and designated as its president by the United States
Constitution. The vice president, as President of the Senate, has the authority (ex officio, for he or she is not an elected member of the Senate) to cast a tie
- breaking vote. Other than this, the rules of the Senate grant its president very little power (in contrast to the powerful office of Speaker of the House of
Representatives).
</item 73>

<item 74>
Two-party system
A two - party system is a party system where two major political parties dominate the government. One of the two parties typically holds a majority in the
legislature and is usually referred to as the majority or governing party while the other is the minority or opposition party. Around the world, the term has
different senses. For example, in the United States, Jamaica, and Malta, the sense of two party system describes an arrangement in which all or nearly all
elected officials belong to one of the only two major parties, and third parties rarely win any seats in the legislature. In such arrangements, two - party
systems are thought to result from various factors like winner takes all election rules. In such systems, while chances for third party candidates winning
election to major national office are remote, it is possible for groups within the larger parties, or in opposition to one or both of them, to exert influence
on the two major parties.
</item 74>

<item 75>
2004 United States presidential election
The morning after the election, the major candidates were neck and neck. It was clear that the result in Ohio, along with two other states who had still not
declared (New Mexico and Iowa), would decide the winner. Bush had established a lead of around 130,000 votes but the Democrats pointed to provisional ballots
that had yet to be counted, initially reported to number as high as 200,000. Bush had preliminary leads of less than 5% of the vote in only four states, but if
Iowa, Nevada and New Mexico had all eventually gone to Kerry, a win for Bush in Ohio would have created a 269–269 tie in the Electoral College. The result of an
electoral tie would cause the election to be decided in the House of Representatives with each state casting one vote, regardless of population. Such a scenario
would almost certainly have resulted in a victory for Bush, as Republicans controlled more House delegations. Therefore, the outcome of the election hinged
solely on the result in Ohio, regardless of the final totals elsewhere.
</item 75>

<item 76>
Era of Good Feelings
The Era of Good Feelings marked a period in the political history of the United States that reflected a sense of national purpose and a desire for unity among
Americans in the aftermath of the War of 1812. The era saw the collapse of the Federalist Party and an end to the bitter partisan disputes between it and the
dominant Democratic - Republican Party during the First Party System. President James Monroe strove to downplay partisan affiliation in making his nominations,
with the ultimate goal of national unity and eliminating parties altogether from national politics. The period is so closely associated with Monroe's presidency
(1817 -- 1825) and his administrative goals that his name and the era are virtually synonymous.
</item 76>

<item 77>
Cabinet of the United States
The heads of the executive departments and all other federal agency heads are nominated by the President and then presented to the Senate for confirmation or
rejection by a simple majority (although before the use of the ``nuclear option ''during the 113th US Congress, they could have been blocked by filibuster,
requiring cloture to be invoked by ​ ⁄ supermajority to further consideration). If approved, they receive their commission scroll, are sworn in and then begin
their duties.
</item 77>

<item 78>
Roman Republic
The Hortensian Law deprived the patricians of their last weapon against the plebeians, and thus resolved the last great political question of the era. No such
important political changes occurred between 287 BC and 133 BC. The important laws of this era were still enacted by the senate. In effect, the plebeians were
satisfied with the possession of power, but did not care to use it. The senate was supreme during this era because the era was dominated by questions of foreign
and military policy. This was the most militarily active era of the Roman Republic.
</item 78>

<item 79>
Affordable Health Care for America Act
The Affordable Health Care for America Act (or HR 3962) was a bill that was crafted by the United States House of Representatives in October 29th of 2009. It
never became law as originally drafted. At the encouragement of the Obama administration, the 111th Congress devoted much of its time to enacting reform of the
United States' health care system. Known as the ``House bill '', HR 3962 was the House of Representatives' chief legislative proposal during the health reform
debate.
</item 79>

<item 80>
Texas House of Representatives
The Speaker of the House is the presiding officer and highest - ranking member of the House. The Speaker's duties include maintaining order within the House,
recognizing members during debate, ruling on procedural matters, appointing members to the various committees and sending bills for committee review. The
Speaker pro tempore is primarily a ceremonial position, but does, by long - standing tradition, preside over the House during its consideration of local and
consent bills.
</item 80>

<item 81>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 81>

<item 82>
Party leaders of the United States House of Representatives
In 1998, with Speaker Newt Gingrich announcing his resignation, both Majority Leader Dick Armey and Majority Whip Tom DeLay did not contest the Speakership
which eventually went to Chief Deputy Whip Dennis Hastert.
</item 82>

<item 83>
114th United States Congress
The One Hundred Fourteenth United States Congress was a meeting of the legislative branch of the United States federal government, composed of the United States
Senate and the United States House of Representatives. It met in Washington, D.C. from January 3, 2015, to January 3, 2017, during the final two full years of
Barack Obama's presidency. The 2014 elections gave the Republicans control of the Senate (and control of both houses of Congress) for the first time since the
109th Congress. With 248 seats in the House of Representatives and 54 seats in the Senate, this Congress began with the largest Republican majority since the
71st Congress of 1929 -- 1931.
</item 83>

<item 84>
Political party
The UK political system, while technically a multi-party system, has functioned generally as a two-party (sometimes called a "two-and-a-half party") system;
since the 1920s the two largest political parties have been the Conservative Party and the Labour Party. Before the Labour Party rose in British politics the
Liberal Party was the other major political party along with the Conservatives. Though coalition and minority governments have been an occasional feature of
parliamentary politics, the first-past-the-post electoral system used for general elections tends to maintain the dominance of these two parties, though each
has in the past century relied upon a third party to deliver a working majority in Parliament. (A plurality voting system usually leads to a two-party system, a
relationship described by Maurice Duverger and known as Duverger's Law.) There are also numerous other parties that hold or have held a number of seats in
Parliament.
</item 84>

<item 85>
Standing Rules of the United States Senate
The Standing Rules of the Senate are the parliamentary procedures adopted by the United States Senate that govern its procedure. The Senate's power to establish
rules derives from Article One, Section 5 of the United States Constitution: ``Each House may determine the rules of its proceedings... ''
</item 85>

<item 86>
2017 Speaker of the United States House of Representatives election
An election for the Speaker of the U.S. House of Representatives took place on January 3, 2017, during the opening day of the 115th United States Congress. The
incumbent speaker, Paul Ryan, was re-elected. The election took place following the Republican Party's victory in the United States House of Representatives
elections, 2016.
</item 86>

<item 87>
Lincoln's House Divided Speech
The House Divided Speech was an address given by Abraham Lincoln, later President of the United States, on June 16, 1858 at what was then the Illinois State
Capitol in Springfield, after he had accepted the Illinois Republican Party's nomination as that state's US senator. The speech became the launching point for
his unsuccessful campaign for the seat, held by Stephen A. Douglas; the campaign would climax with the Lincoln - Douglas debates of 1858.
</item 87>

<item 88>
History of United States debt ceiling
The history of United States debt ceiling deals with movements in the United States debt ceiling since it was created in 1917. Management of the United States
public debt is an important part of the macroeconomics of the United States economy and finance system, and the debt ceiling is a limitation on the federal
government's ability to manage the economy and finance system. The debt ceiling is also a limitation on the federal government's ability to finance government
operations, and the failure of Congress to authorise an increase in the debt ceiling has resulted in crises, especially in recent years. The debt ceiling has
been suspended since October 30, 2015.
</item 88>

<item 89>
115th United States Congress
The One Hundred Fifteenth United States Congress is the current meeting of the legislative branch of the United States federal government, composed of the
Senate and the House of Representatives. It meets in Washington, D.C. from January 3, 2017, to January 3, 2019, during the final weeks of the Obama presidency
and the first two years of Donald Trump's presidency. The November 2016 elections maintained Republican control of both the House and Senate.
</item 89>

<item 90>
2014 United States Senate elections
The Republicans regained the majority of the Senate in the 114th Congress, which started in January 2015; the Republicans had not controlled the Senate since
January 2007. They had needed a net gain of at least six seats to obtain a majority. They held all of their seats, and gained nine Democratic - held seats.
Republicans defeated five Democratic incumbents:
</item 90>

<item 91>
United States Congress
The Congress meets in the United States Capitol in Washington, D.C. Both senators and representatives are chosen through direct election, though vacancies in
the Senate may be filled by a gubernatorial appointment. Congress has 535 voting members: 435 Representatives and 100 Senators. The House of Representatives has
six non-voting members representing Puerto Rico, American Samoa, Guam, the Northern Mariana Islands, the U.S. Virgin Islands, and Washington, D.C. in addition
to its 435 voting members. Although they can not vote, these members can sit on congressional committees and introduce legislation.
</item 91>

<item 92>
1886 United States House of Representatives elections
Elections to the United States House of Representatives were held in 1886 for Representatives to the 50th Congress, taking place in the middle of President
Grover Cleveland's first term.
</item 92>

<item 93>
John Kerry
Most analyses place Kerry's voting record on the left within the Senate Democratic caucus. During the 2004 presidential election he was portrayed as a staunch
liberal by conservative groups and the Bush campaign, who often noted that in 2003 Kerry was rated the National Journal's top Senate liberal. However, that
rating was based only upon voting on legislation within that past year. In fact, in terms of career voting records, the National Journal found that Kerry is the
11th most liberal member of the Senate. Most analyses find that Kerry is at least slightly more liberal than the typical Democratic Senator. Kerry has stated
that he opposes privatizing Social Security, supports abortion rights for adult women and minors, supports same-sex marriage, opposes capital punishment except
for terrorists, supports most gun control laws, and is generally a supporter of trade agreements. Kerry supported the North American Free Trade Agreement and
Most Favored Nation status for China, but opposed the Central American Free Trade Agreement.[citation needed]
</item 93>

<item 94>
Parliament
In the United Kingdom, Parliament consists of the House of Commons, the House of Lords, and the Monarch. The House of Commons is composed of 650 (soon to be
600) members who are directly elected by British citizens to represent single - member constituencies. The leader of a Party that wins more than half the seats,
or less than half but is able to gain the support of smaller parties to achieve a majority in the house is invited by the Monarch to form a government. The
House of Lords is a body of long - serving, unelected members: Lords Temporal - 92 of whom inherit their titles (and of whom 90 are elected internally by
members of the House to lifetime seats), 588 of whom have been appointed to lifetime seats, and Lords Spiritual - 26 bishops, who are part of the house while
they remain in office.
</item 94>

<item 95>
House of Commons of Canada
House of Commons of Canada Chambre des communes du Canada 42nd Parliament Type Type Lower House of the Parliament of Canada Leadership Speaker Geoff Regan,
Liberal Since December 3, 2015 Prime Minister Justin Trudeau, Liberal Since November 4, 2015 Leader of the Official Opposition Andrew Scheer, Conservative Since
May 27, 2017 Leader of the Government in the House of Commons Bardish Chagger, Liberal Since August 19, 2016 Opposition House Leader Candice Bergen,
Conservative Since September 15, 2016 Structure Seats 338 Political groups HM Government Liberal Party (183) HM Loyal Opposition Conservative Party (97) Other
Parties New Democratic Party (44) Bloc Québécois (10) Green Party (1) Independent (2) Vacant (1) Salary C $172,700 (sessional indemnity effective April 1, 2017)
Elections Voting system First - past - the - post Last election October 19, 2015 Next election Scheduled for October 21, 2019 Meeting place Centre Block --
Parliament Hill Ottawa Website www.ourcommons.ca
</item 95>

<item 96>
Party leaders of the United States Senate
The Senate Majority and Minority Leaders are two United States Senators and members of the party leadership of the United States Senate. These leaders serve as
the chief Senate spokespeople for the political parties respectively holding the majority and the minority in the United States Senate, and manage and schedule
the legislative and executive business of the Senate. They are elected to their positions in the Senate by their respective party caucuses, the Senate
Democratic Caucus and the Senate Republican Conference.
</item 96>

<item 97>
Tim Schaffer
Tim Schaffer (born January 25, 1963) is a Republican member of the Ohio Senate. He was a member of the Ohio House of Representatives from 2001 until 2006, and
of the Ohio Senate from 2007 to 2014 and also previously represented the 77th District of the Ohio House of Representatives from 2015 until 2019.
</item 97>

<item 98>
Republican Party (United States)
Founded in the Northern states in 1854 by anti-slavery activists, modernizers, ex Whigs and ex Free Soilers, the Republican Party quickly became the principal
opposition to the dominant Democratic Party and the briefly popular Know Nothing Party. The main cause was opposition to the Kansas -- Nebraska Act, which
repealed the Missouri Compromise by which slavery was kept out of Kansas. The Northern Republicans saw the expansion of slavery as a great evil. The first
public meeting of the general ``anti-Nebraska ''movement where the name`` Republican'' was suggested for a new anti-slavery party was held on March 20, 1854, in
a schoolhouse in Ripon, Wisconsin. The name was partly chosen to pay homage to Thomas Jefferson's Republican Party.
</item 98>

<item 99>
Patriot Day
A bill to make September 11 a national day of mourning was introduced in the U.S. House on October 25, 2001, by Rep. Vito Fossella (R - NY) with 22 co-sponsors,
among them 11 Democrats and 11 Republicans. The bill requested that the President designate September 11 of each year as Patriot Day. Joint Resolution 71 passed
the House by a vote of 407 -- 0, with 25 members not voting. The bill passed the Senate unanimously on November 30. President Bush signed the resolution into
law on December 18 as Pub. L. 107 -- 89. On September 4, 2002, President Bush used the authority of the resolution to proclaim September 11, 2002, as the first
Patriot Day.
</item 99>

<item 100>
Two-party system
In contrast, in the United Kingdom and Australia and in other parliamentary systems and elsewhere, the term two - party system is sometimes used to indicate an
arrangement in which two major parties dominate elections but in which there are viable third parties which do win seats in the legislature, and in which the
two major parties exert proportionately greater influence than their percentage of votes would suggest.
</item 100>
=== END ITEM id=9fe39bbed1cc1b91 ===
