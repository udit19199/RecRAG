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

=== ITEM id=aa8d2c42e757a608 ===
Gold sentences and facts:
Sentence 0: The address fulfills rules in Article II, Section 3 of the U.S. Constitution, requiring the President to periodically ``give to the Congress Information of the State of the Union, and recommend to their Consideration such measures as he shall judge necessary and expedient. ''During most of the country's first century, the President primarily only submitted a written report to Congress. After 1913, Woodrow Wilson, the 28th U.S. President, began the regular practice of delivering the address to Congress in person as a way to rally support for his agenda. With the advent of radio and television, the address is now broadcast live across the country on many networks.
  Fact 0.0: The address fulfills rules in Article II, Section 3 of the U.S. Constitution.
  Fact 0.1: The constitutional rule requires the President to periodically give to the Congress Information of the State of the Union.
  Fact 0.2: The constitutional rule requires the President to recommend to their Consideration such measures as he shall judge necessary and expedient.
  Fact 0.3: During most of the country's first century, the President primarily only submitted a written report to Congress.
  Fact 0.4: After 1913, Woodrow Wilson, the 28th U.S. President, began the regular practice of delivering the address to Congress in person.
  Fact 0.5: Woodrow Wilson delivered the address in person as a way to rally support for his agenda.
  Fact 0.6: With the advent of radio and television, the address is now broadcast live across the country on many networks.
Sentence 1: Jessie Woodrow Wilson Sayre (August 28, 1887 – January 15, 1933) was a daughter of US President Woodrow Wilson and Ellen Louise Axson. She was a political activist, and "She worked vigorously for women's suffrage, social issues, and to promote her father's call for a League of Nations, and emerged as a force in the Massachusetts Democratic Party."
  Fact 1.0: Jessie Woodrow Wilson Sayre (August 28, 1887 – January 15, 1933) was a daughter of US President Woodrow Wilson and Ellen Louise Axson.
  Fact 1.1: Jessie Woodrow Wilson Sayre was a political activist.
  Fact 1.2: Jessie Woodrow Wilson Sayre worked vigorously for women's suffrage.
  Fact 1.3: Jessie Woodrow Wilson Sayre worked vigorously for social issues.
  Fact 1.4: Jessie Woodrow Wilson Sayre worked to promote her father's call for a League of Nations.
  Fact 1.5: Jessie Woodrow Wilson Sayre emerged as a force in the Massachusetts Democratic Party.

Retrieved items:
<item 1>
Admission to the Union
The Admission to the Union Clause of the United States Constitution, oftentimes called the New States Clause, and found at Article IV, Section 3, Clause 1,
authorizes the Congress to admit new states into the United States beyond the thirteen already in existence at the time the Constitution went into effect.
</item 1>

<item 2>
2017 Speaker of the United States House of Representatives election
An election for the Speaker of the U.S. House of Representatives took place on January 3, 2017, during the opening day of the 115th United States Congress. The
incumbent speaker, Paul Ryan, was re-elected. The election took place following the Republican Party's victory in the United States House of Representatives
elections, 2016.
</item 2>

<item 3>
Samoa
Fiame Mata'afa Faumuina Mulinu’u II, one of the four highest-ranking paramount chiefs in the country, became Samoa's first Prime Minister. Two other paramount
chiefs at the time of independence were appointed joint heads of state for life. Tupua Tamasese Mea'ole died in 1963, leaving Malietoa Tanumafili II sole head
of state until his death on 11 May 2007, upon which Samoa changed from a constitutional monarchy to a parliamentary republic de facto. The next Head of State,
Tuiatua Tupua Tamasese Efi, was elected by the legislature on 17 June 2007 for a fixed five-year term, and was re-elected unopposed in July 2012.
</item 3>

<item 4>
Virginia Dare
Virginia Dare (born August 18, 1587, date of death unknown) was the first English child born in a New World English overseas possession, and was named after the
territory of Virginia, her birthplace. Her parents were Ananias Dare and Eleanor White (also spelled Ellinor or Elyonor).
</item 4>

<item 5>
Elizabeth II
Elizabeth gave birth to her first child, Prince Charles, on 14 November 1948. One month earlier, the King had issued letters patent allowing her children to use
the style and title of a royal prince or princess, to which they otherwise would not have been entitled as their father was no longer a royal prince. A second
child, Princess Anne, was born in 1950.
</item 5>

<item 6>
Manmohan Singh
Manmohan Singh (; born 26 September 1932) is an Indian economist and politician who served as the Prime Minister of India from 2004 to 2014. The first Sikh in
office, Singh was also the first prime minister since Jawaharlal Nehru to be re-elected after completing a full five-year term.
</item 6>

<item 7>
Matilde Zimmermann
Matilde Zimmermann (born September 6, 1943) is an American author and professor who ran as the Socialist Workers Party candidate for United States Vice
President in 1980. The party had three different Presidential candidates that year, Andrew Pulley, Richard H. Congress and Clifton DeBerry depending on the
state. She was at the time a writer for the party newspaper "The Militant". Zimmermann also ran as an alternate vice presidential candidate for Andrea Gonzales
in some states in 1984; Melvin T. Mason was the presidential candidate.
</item 7>

<item 8>
Dwight D. Eisenhower
The Democrats gained a majority in both houses in the 1954 election. Eisenhower had to work with the Democratic Majority Leader Lyndon B. Johnson (later U.S.
president) in the Senate and Speaker Sam Rayburn in the House, both from Texas. Joe Martin, the Republican Speaker from 1947 to 1949 and again from 1953 to
1955, wrote that Eisenhower "never surrounded himself with assistants who could solve political problems with professional skill. There were exceptions, Leonard
W. Hall, for example, who as chairman of the Republican National Committee tried to open the administration's eyes to the political facts of life, with
occasional success. However, these exceptions were not enough to right the balance."
</item 8>

<item 9>
Debbie Wasserman Schultz
Deborah Wasserman Schultz (; born September 27, 1966) is an American politician serving as the U.S. Representative for Florida's 23rd congressional district,
first elected to Congress in 2004. A Democrat, she is a past Chair of the Democratic National Committee.
</item 9>

<item 10>
Ebenezer Child
Child was an American composer and compiler of sacred music in the early nineteenth century. He was also a farmer and town official in Vermont.
</item 10>

<item 11>
Ellen Hamlin
Ellen Vesta Emery Hamlin (September 14, 1835 – February 1, 1925) was the second wife of Vice President Hannibal Hamlin who served in the first term of the
administration of President Abraham Lincoln. They were married a year after the death of his first wife Sarah Jane Emery in 1855 who was also her half-sister.
She had two children with Hannibal Hamlin: Hannibal Emery, who later became the attorney general of Maine, and Frank. Hamlin also had four children from his
first marriage: George Hamlin, Charles Hamlin, Cyrus Hamlin, and Sarah Hamlin Batchelder.
</item 11>

<item 12>
Anna Claypoole Peale
Anna Claypoole Peale was born on March 6, 1791, in Philadelphia, Pennsylvania, to James Peale (1749–1831) and Mary Chambers Claypoole Peale (1753–1829). Anna
was the fourth of six children, and the third daughter. Her siblings were: Jane Ramsay (1785–1834), Maria (1787–1866), James Jr. (1789–1876), Margaretta
Angelica (1795–1882), Sarah Miriam (Sally) (1800–1885) and Eleanor. Anna was the only child to carry the Claypoole name, and used it throughout her career.
</item 12>

<item 13>
President of the Senate
The Vice President of the United States is assigned the responsibility of presiding over the Senate and designated as its president by the United States
Constitution. The vice president, as President of the Senate, has the authority (ex officio, for he or she is not an elected member of the Senate) to cast a tie
- breaking vote. Other than this, the rules of the Senate grant its president very little power (in contrast to the powerful office of Speaker of the House of
Representatives).
</item 13>

<item 14>
Ron Ehrenreich
Ron Ehrenreich (born 1950) is an American credit union officer and teacher. He was the Vice-Presidential candidate for the Socialist Party USA in the 1988
United States presidential election, as the running mate of Willa Kenoyer. The ticket received 3,882 votes, 2,587 of the votes came from New Jersey. He has been
the treasurer of the Syracuse Cooperative Federal Credit Union since its opening in 1982. He later ran as a Green Party candidate for Onondaga County, New York
Comptroller in 1999. Ron is married to Sondra Roth, and has two children, Hanah and Sam.
</item 14>

<item 15>
Charles E. Jefferson
Charles E. Jefferson is a former Democratic member of the Illinois House of Representatives, who represented the 67th District from April 2001 to July 2014. He
served as Assistant Majority Leader. He resigned from the Illinois House of Representatives July 1, 2014. He was a member of the Winnebago County Board prior to
serving as a State Representative.
</item 15>

<item 16>
Sidney Peel
Peel was the second son of Arthur Peel, 1st Viscount Peel, Speaker of the House of Commons and the youngest son of Prime Minister Sir Robert Peel, Bt. His
mother was Adelaide, daughter of William Stratford Dugdale. Peel sat as Member of Parliament for Uxbridge bretween 1918 and 1922. He was also a Colonel in the
British Army. In 1936 he was created a Baronet, of Eyeworth in the County of Bedford.
</item 16>

<item 17>
1946 United States House of Representatives elections
Truman was Vice President under President Franklin D. Roosevelt and was thrust into the presidency following Roosevelt's death. Truman did not garner the same
support as the deceased president. Democrats had controlled Congress since 1931, for 16 years, and Roosevelt had been elected to a record four terms in office.
The 1946 election resulted in Republicans picking up 55 seats to win majority control. Joseph William Martin, Jr., Republican of Massachusetts, became Speaker
of the House, exchanging places with Sam Rayburn, Democrat of Texas, who became the new Minority Leader. The Democratic defeat was the largest since they were
trounced in the 1928 pro-Republican wave that brought Herbert Hoover to power.
</item 17>

<item 18>
Geraldine Ferraro
Geraldine Anne ``Gerry ''Ferraro (August 26, 1935 -- March 26, 2011) was an American attorney and Democratic Party politician who served in the United States
House of Representatives. In 1984, she was the first female vice presidential candidate representing a major American political party.
</item 18>

<item 19>
110th United States Congress
The Democratic Party controlled a majority in both chambers for the first time since the end of the 103rd Congress in 1995. Although the Democrats held fewer
than 50 Senate seats, they had an operational majority because the two independent senators caucused with the Democrats for organizational purposes. No
Democratic - held seats had fallen to the Republican Party in the 2006 elections. Democrat Nancy Pelosi became the first woman Speaker of the House. The House
also received the first Muslim (Keith Ellison) and Buddhist (Hank Johnson and Mazie Hirono) members of Congress.
</item 19>

<item 20>
Jessie Woodrow Wilson Sayre
Jessie Woodrow Wilson Sayre (August 28, 1887 – January 15, 1933) was a daughter of US President Woodrow Wilson and Ellen Louise Axson. She was a political
activist, and "She worked vigorously for women's suffrage, social issues, and to promote her father's call for a League of Nations, and emerged as a force in
the Massachusetts Democratic Party."
</item 20>

<item 21>
United States House of Representatives
The presiding officer is the Speaker of the House, who is elected by the members thereof and is therefore traditionally the leader of the controlling party. He
or she and other floor leaders are chosen by the Democratic Caucus or the Republican Conference, depending on whichever party has more voting members. The House
meets in the south wing of the United States Capitol.
</item 21>

<item 22>
Mary Ann Love
Mary Ann Love (born February 21, 1940) is an American politician from Maryland and a member of the Democratic Party. She served 4 full terms in the Maryland
House of Delegates, representing Maryland's District 32. Love was originally appointed to the seat in 1993, but has since been elected in her own right. She
most recently served on the Economic Matters Committee. Love declined to run for reelection in 2014.
</item 22>

<item 23>
John Blair Smith Todd
John Blair Smith Todd (April 4, 1814 – January 5, 1872) was a Delegate from Dakota Territory to the United States House of Representatives and a general in the
Union Army during the American Civil War.
</item 23>

<item 24>
Jesse Bennett
Dr. Jesse Bennett (July 10, 1769 -- July 13, 1842) was the first American physician to perform a successful Caesarean section, which he performed on his own
wife at the birth of their only child on January 14, 1794.
</item 24>

<item 25>
1824 United States presidential election
The United States presidential election of 1824 was the tenth quadrennial presidential election, held from Tuesday, October 26, to Thursday, December 2, 1824.
John Quincy Adams was elected President on February 9, 1825. The election was the only one in history to be decided by the House of Representatives under the
provisions of the Twelfth Amendment to the United States Constitution after no candidate secured a majority of the electoral vote. It was also the first U.S.
presidential election where the popular vote was recorded, and the only presidential election in which the candidate who received a plurality of electoral votes
(Andrew Jackson) did not become President, a source of great bitterness for Jackson and his supporters, who proclaimed the election of Adams a corrupt bargain.
</item 25>

<item 26>
David Gardiner Tyler
David Gardiner Tyler (July 12, 1846 – September 5, 1927), was a U.S. Democratic Party politician and the ninth child and fourth son of John Tyler, the tenth
President of the United States.
</item 26>

<item 27>
Monarchy of the United Kingdom
In 1714, Queen Anne was succeeded by her second cousin, and Sophia's son, George I, Elector of Hanover, who consolidated his position by defeating Jacobite
rebellions in 1715 and 1719. The new monarch was less active in government than many of his British predecessors, but retained control over his German kingdoms,
with which Britain was now in personal union. Power shifted towards George's ministers, especially to Sir Robert Walpole, who is often considered the first
British prime minister, although the title was not then in use. The next monarch, George II, witnessed the final end of the Jacobite threat in 1746, when the
Catholic Stuarts were completely defeated. During the long reign of his grandson, George III, Britain's American colonies were lost, the former colonies having
formed the United States of America, but British influence elsewhere in the world continued to grow, and the United Kingdom of Great Britain and Ireland was
created by the Acts of Union 1800.
</item 27>

<item 28>
Marty McFly
Marty McFly is the youngest of three children of George McFly and Lorraine Baines-McFly. He has a brother, Dave McFly, and a sister, Linda McFly. In addition,
he has an uncle, Joey, who is serving a prison sentence in 1985 and is denied parole.
</item 28>

<item 29>
Twelfth Amendment to the United States Constitution
The person having the greatest number of votes as Vice-President, shall be the Vice-President, if such number be a majority of the whole number of Electors
appointed, and if no person have a majority, then from the two highest numbers on the list, the Senate shall choose the Vice-President; a quorum for the purpose
shall consist of two - thirds of the whole number of Senators, and a majority of the whole number shall be necessary to a choice. But no person constitutionally
ineligible to the office of President shall be eligible to that of Vice-President of the United States.
</item 29>

<item 30>
State of the Union
The address fulfills rules in Article II, Section 3 of the U.S. Constitution, requiring the President to periodically ``give to the Congress Information of the
State of the Union, and recommend to their Consideration such measures as he shall judge necessary and expedient. ''During most of the country's first century,
the President primarily only submitted a written report to Congress. After 1913, Woodrow Wilson, the 28th U.S. President, began the regular practice of
delivering the address to Congress in person as a way to rally support for his agenda. With the advent of radio and television, the address is now broadcast
live across the country on many networks.
</item 30>

<item 31>
Party leaders of the United States Senate
The Constitution designates the Vice President of the United States as President of the United States Senate. The Constitution also calls for a President pro
tempore to serve as the leader of the body when the President of the Senate (the Vice President) is absent. In practice, neither the Vice President nor the
President pro tempore -- customarily the most senior (longest - serving) Senator in the majority party -- actually presides over the Senate on a daily basis;
that task is given to junior Senators of the majority party. Since the Vice President may be of a different party than the majority and is not a member subject
to discipline, the rules of procedure of the Senate give the presiding officer very little power and none beyond the presiding role. For these reasons, it is
the Majority Leader who, in practice, manages the Senate. This is in contrast to the House of Representatives where the elected Speaker of the House has a great
deal of discretionary power and generally presides over votes on bills.
</item 31>

<item 32>
Dean Sanpei
Dean Sanpei is an American politician and a Republican member of the Utah House of Representatives representing District 63 since his June 10, 2010 appointment
to fill the vacancy caused by the resignation of Stephen Clark. He lives in Provo with his wife, Hinckley, and their two children: Joelle and Timothy.
</item 32>

<item 33>
Lincoln's House Divided Speech
The House Divided Speech was an address given by Abraham Lincoln, later President of the United States, on June 16, 1858 at what was then the Illinois State
Capitol in Springfield, after he had accepted the Illinois Republican Party's nomination as that state's US senator. The speech became the launching point for
his unsuccessful campaign for the seat, held by Stephen A. Douglas; the campaign would climax with the Lincoln - Douglas debates of 1858.
</item 33>

<item 34>
Daniel Poling
Daniel Joseph Poling (born October 3, 1954 in Parkersburg, West Virginia) is an American politician and a Democratic member of the West Virginia House of
Delegates representing District 10 since his January 2007 appointment by West Virginia Governor Joe Manchin to fill the vacancy caused by the resignation of
Representative J. D. Beane.
</item 34>

<item 35>
State of the Union
The State of the Union address is a speech presented by the President of the United States to a joint session of the United States Congress, except in the first
year of a new president's term. The address not only reports on the condition of the nation but also allows the President to outline his legislative agenda (for
which he needs the cooperation of Congress) and national priorities. The address fulfills rules in Article II, Section 3 of the U.S. Constitution, requiring the
President to periodically give Congress information on the ``state of the union ''and recommend any measures that he believes are necessary and expedient.
During most of the country's first century, the President primarily only submitted a written report to Congress. With the advent of radio and television, the
address is now broadcast live across the country on most networks.
</item 35>

<item 36>
Ohio
On February 19, 1803, U.S. President Thomas Jefferson signed an act of Congress that approved Ohio's boundaries and constitution. However, Congress had never
passed a resolution formally admitting Ohio as the 17th state. The current custom of Congress declaring an official date of statehood did not begin until 1812,
with Louisiana's admission as the 18th state. Although no formal resolution of admission was required, when the oversight was discovered in 1953, Ohio
congressman George H. Bender introduced a bill in Congress to admit Ohio to the Union retroactive to March 1, 1803, the date on which the Ohio General Assembly
first convened. At a special session at the old state capital in Chillicothe, the Ohio state legislature approved a new petition for statehood that was
delivered to Washington, D.C. on horseback. On August 7, 1953 (the year of Ohio's 150th anniversary), President Eisenhower signed a congressional joint
resolution that officially declared March 1, 1803, the date of Ohio's admittance into the Union.
</item 36>

<item 37>
Joseph A. Sullivan
Joseph A. Sullivan (August 9, 1911 – March 15, 2002) was a former Democratic member of the Pennsylvania House of Representatives.
</item 37>

<item 38>
United States House of Representatives
The composition of the House is established by Article One of the United States Constitution. The House is composed of Representatives who sit in congressional
districts that are allocated to each of the 50 states on a basis of population as measured by the U.S. Census, with each district entitled to one
representative. Since its inception in 1789, all Representatives have been directly elected. The total number of voting representatives is fixed by law at 435.
As of the 2010 Census, the largest delegation is that of California, with fifty - three representatives. Seven states have the smallest delegation possible, a
single representative: Alaska, Delaware, Montana, North Dakota, South Dakota, Vermont, and Wyoming.
</item 38>

<item 39>
George Stephanopoulos
George Stephanopoulos Senior Advisor to the President In office June 7, 1993 -- December 10, 1996 President Bill Clinton Preceded by Bruce Lindsey Succeeded by
Sidney Blumenthal White House Director of Communications In office January 20, 1993 -- June 7, 1993 President Bill Clinton Preceded by Margaret Tutwiler
Succeeded by Mark Gearan Personal details George Robert Stephanopoulos (1961 - 02 - 10) February 10, 1961 (age 57) Fall River, Massachusetts, U.S. Political
party Democratic Spouse (s) Alexandra Wentworth (m. 2001) Children Education Columbia University (BA) Balliol College, Oxford (MA) Website Official website
</item 39>

<item 40>
Mitt Romney
Willard Mitt Romney was born on March 12, 1947, at Harper University Hospital in Detroit, Michigan, one of four children born to automobile executive George W.
Romney (1907–1995) and homemaker Lenore Romney (née LaFount; 1908–1998). His mother was a native of Logan, Utah, and his father was born to American parents in
a Mormon colony in Chihuahua, Mexico. Of primarily English descent, he also has Scottish and German ancestry. A fifth-generation member of the LDS Church, he is
a great-grandson of Miles Park Romney and a great-great-grandson of Miles Romney, who converted to the faith in its first decade. Another
great-great-grandfather, Parley P. Pratt, helped lead the early church.
</item 40>

<item 41>
51st state
Other less likely contenders are Guam and the United States Virgin Islands, both of which are unincorporated organized territories of the United States. Also,
the Northern Mariana Islands and American Samoa, an unorganized, unincorporated territory, could both attempt to gain statehood. Some proposals call for the
Virgin Islands to be admitted with Puerto Rico as one state (often known as the proposed "Commonwealth of Prusvi", for Puerto Rico/U.S. Virgin Islands, or as
"Puerto Virgo"), and for the amalgamation of U.S. territories or former territories in the Pacific Ocean, in the manner of the "Greater Hawaii" concept of the
1960s. Guam and the Northern Mariana Islands would be admitted as one state, along with Palau, the Federated States of Micronesia, and the Marshall Islands
(although these latter three entities are now separate sovereign nations, which have Compact of Free Association relationships with the United States).
</item 41>

<item 42>
Era of Good Feelings
The Era of Good Feelings marked a period in the political history of the United States that reflected a sense of national purpose and a desire for unity among
Americans in the aftermath of the War of 1812. The era saw the collapse of the Federalist Party and an end to the bitter partisan disputes between it and the
dominant Democratic - Republican Party during the First Party System. President James Monroe strove to downplay partisan affiliation in making his nominations,
with the ultimate goal of national unity and eliminating parties altogether from national politics. The period is so closely associated with Monroe's presidency
(1817 -- 1825) and his administrative goals that his name and the era are virtually synonymous.
</item 42>

<item 43>
The First Time Ever I Saw Your Face
``The First Time Ever I Saw Your Face ''is a 1957 folk song written by British political singer / songwriter Ewan MacColl for Peggy Seeger, who later became his
wife, to sing. At the time, the couple were lovers, although MacColl was married to someone else. Seeger sang the song when the duo performed in folk clubs
around Britain. During the 1960s, it was recorded by various folk singers and became a major international hit for Roberta Flack in 1972, winning the Grammy
Awards for Record and Song of the Year. Billboard ranked it as the No. 1 song of the year for 1972.
</item 43>

<item 44>
Hillary Clinton
Raised in the Chicago suburb of Park Ridge, Clinton graduated from Wellesley College in 1969 and earned a Juris Doctor from Yale Law School in 1973. After
serving as a congressional legal counsel, she moved to Arkansas and married future president Bill Clinton in 1975; the two had met at Yale. In 1977, she
co-founded Arkansas Advocates for Children and Families. She was appointed the first female chair of the Legal Services Corporation in 1978, and became the
first female partner at Little Rock's Rose Law Firm the following year. As First Lady of Arkansas, she led a task force whose recommendations helped reform
Arkansas's public schools.
</item 44>

<item 45>
Edward Burleson
Edward Burleson (December 15, 1798 – December 26, 1851) was the third Vice President of the Republic of Texas. After Texas was annexed to the United States, he
served in the State Senate. Prior to his government service in Texas, he was a commander of Texian Army forces during the Texas Revolution. Before moving to
Texas, he served in militias in Alabama, Missouri, and Tennessee, and fought in the War of 1812. Burleson was the soldier that was given Santa Anna's sword when
he surrendered.
</item 45>

<item 46>
Washington (state)
Washington (/ ˈwɒʃɪŋtən / (listen)) is a state in the Pacific Northwest region of the United States. Named after George Washington, the first President of the
United States, the state was made out of the western part of the Washington Territory, which had been ceded by Britain in 1846 in accordance with the Oregon
Treaty in the settlement of the Oregon boundary dispute. It was admitted to the Union as the 42nd state in 1889. Olympia is the state capital. Washington is
sometimes referred to as Washington State or the State of Washington to distinguish it from Washington, D.C., the capital of the U.S., which is often shortened
to Washington.
</item 46>

<item 47>
Pledge of Allegiance
In 1923, the National Flag Conference called for the words ``my Flag ''to be changed to`` the Flag of the United States,'' so that new immigrants would not
confuse loyalties between their birth countries and the US. The words ``of America ''were added a year later. Congress officially recognized the Pledge for the
first time, in the following form, on June 22, 1942:
</item 47>

<item 48>
Natural-born-citizen clause
The U.S. Constitution uses but does not define the phrase ``natural born Citizen '', and various opinions have been offered over time regarding its precise
meaning. The consensus of early 21st - century constitutional scholars, together with relevant case law, is that natural - born citizens include, subject to
exceptions, those born in the United States. Many scholars have also concluded that those who meet the legal requirements for U.S. citizenship`` at the moment
of birth'', regardless of place of birth, are also natural - born citizens. Every president to date was either a citizen at the adoption of the Constitution in
1789 or was born in the United States; of these there have been seven that had at least one parent who was not born on U.S. soil.
</item 48>

<item 49>
1936 United States presidential election
Roosevelt won in a landslide, carrying 46 of the 48 states and bringing in many additional Democratic members of Congress. After Lyndon B. Johnson's 61.1
percent share of the popular vote in 1964, Roosevelt's 60.8 percent is the second - largest percentage in U.S. history since the nearly unopposed election of
James Monroe in 1820, and his 98.5% of the electoral vote is the highest in two - party competition. Roosevelt won the largest number of electoral votes ever
recorded at that time, so far only surpassed by Ronald Reagan in 1984, when seven more electoral votes were available to contest. Garner won the highest
percentage of the electoral vote of any vice president. Landon became the second official major - party candidate since the current system was established to
win fewer than ten electoral votes by tying William Howard Taft, who won eight votes in his unsuccessful re-election campaign in 1912. No major - party
candidate has won so few electoral votes since this election. The closest anyone has come was Reagan's 1984 opponent Walter Mondale, who won only thirteen
electoral votes.
</item 49>

<item 50>
Speaker of the United States House of Representatives
The Speaker of the House is the presiding officer of the United States House of Representatives. The office was established in 1789 by Article I, Section 2 of
the United States Constitution. The Speaker is the political and parliamentary leader of the House of Representatives, and is simultaneously the House's
presiding officer, de facto leader of the body's majority party, and the institution's administrative head. Speakers also perform various other administrative
and procedural functions. Given these several roles and responsibilities, the Speaker usually does not personally preside over debates. That duty is instead
delegated to members of the House from the majority party. Neither does the Speaker regularly participate in floor debates nor vote.
</item 50>
=== END ITEM id=aa8d2c42e757a608 ===
