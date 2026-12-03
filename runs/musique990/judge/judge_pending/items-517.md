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

=== ITEM id=3f6f60e38937034a ===
Gold sentences and facts:
Sentence 0: The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire). Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a ``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but this plan was ended by the Battle of Chinsurah. After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also abolished.
  Fact 0.0: The break-up of the centralised Mughal empire by 1750 led to the creation of numerous semi-independent kingdoms.
  Fact 0.1: The semi-independent kingdoms were all provinces of the former Mughal empire.
  Fact 0.2: Nawab Siraj ud-Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757.
  Fact 0.3: After the Battle of Plassey, the Nawab of Bengal became a 'puppet ruler' depending on military support from the British East India Company to secure his throne.
  Fact 0.4: Siraj-ud-Daulah was replaced by Mir Jaffer.
  Fact 0.5: Robert Clive personally led Mir Jaffer to the throne.
  Fact 0.6: Mir Jaffer was led to the throne after the British triumph in the battle.
  Fact 0.7: Mir Jaffer briefly tried to re-assert his power by allying with the Dutch.
  Fact 0.8: The Dutch alliance plan was ended by the Battle of Chinsurah.
  Fact 0.9: After the defeat at the Battle of Buxar, and the grant of the Diwani (revenue collection) of Bengal by Mughal Emperor Shah Alam II to the British East India Company in August 1765, the Nawab's authority became restricted.
  Fact 0.10: Warren Hastings was appointed by the East India Company as its first Governor General of Bengal in 1773.
  Fact 0.11: By 1773, the British East India Company asserted much authority.
  Fact 0.12: By 1773, the British East India Company formed the Bengal Presidency over areas ruled by the Nawabs, i.e. the Bengal subah, along with some other regions.
  Fact 0.13: By 1773, the British East India Company abolished the system of Dual Government.
  Fact 0.14: In 1793, during Nawab Mubarak ud-Daulah's reign, the Nizamat (military power, civil and criminal justice) was abolished.
  Fact 0.15: In 1793, the British East India Company annexed this former Mughal province as part of its empire.
  Fact 0.16: In 1793, the British East India Company took complete control of the region.
  Fact 0.17: In 1793, the Nawabs of Bengal became mere pensioners of the British East India Company.
  Fact 0.18: All the Diwan offices except the Diwan Ton were also abolished.
Sentence 1: Britain's imperialist ambitions can be seen as early as the sixteenth century. In 1599 the British East India Company was established and was chartered by Queen Elizabeth in the following year. With the establishment of trading posts in India, the British were able to maintain strength relative to others empires such as the Portuguese who already had set up trading posts in India. In 1767 political activity caused exploitation of the East India Company causing the plundering of the local economy, almost bringing the company into bankruptcy.
  Fact 1.0: Britain's imperialist ambitions can be seen as early as the sixteenth century.
  Fact 1.1: In 1599 the British East India Company was established.
  Fact 1.2: Queen Elizabeth chartered the British East India Company in the following year.
  Fact 1.3: With the establishment of trading posts in India, the British were able to maintain strength relative to other empires.
  Fact 1.4: The Portuguese had already set up trading posts in India.
  Fact 1.5: In 1767, political activity caused exploitation of the East India Company.
  Fact 1.6: The exploitation of the East India Company caused the plundering of the local economy.
  Fact 1.7: The exploitation of the East India Company almost brought the company into bankruptcy.

Retrieved items:
<item 1>
Nawabs of Bengal and Murshidabad
The break - up of the centralised Mughal empire by 1750, led to the creation of numerous semi-independent kingdoms (all provinces of the former Mughal empire).
Nawab Siraj ud - Daulah was defeated by the British forces of Sir Robert Clive in the Battle of Plassey in 1757. Thereafter the Nawab of Bengal became a
``puppet ruler ''depending on military support from British East India company to secure their throne. Siraj - ud - Daulah was replaced by Mir Jaffer. He was
personally led to the throne by Robert Clive, after triumph of the British in the battle. He briefly tried to re-assert his power by allying with the Dutch, but
this plan was ended by the Battle of Chinsurah.
</item 1>

<item 2>
East India Company
By 1803, at the height of its rule in India, the British East India company had a private army of about 260,000 -- twice the size of the British Army, with
Indian revenues of £13,464,561, and expenses of £14,017,473. The company eventually came to rule large areas of India with its private armies, exercising
military power and assuming administrative functions. Company rule in India effectively began in 1757 and lasted until 1858, when, following the Indian
Rebellion of 1857, the Government of India Act 1858 led to the British Crown's assuming direct control of the Indian subcontinent in the form of the new British
Raj.
</item 2>

<item 3>
Nawabs of Bengal and Murshidabad
After the defeat at Battle of Buxar and grant of the Diwani (revenue collection) of Bengal by the then Mughal Emperor Shah Alam II, to the British East India
Company in August 1765 and the appointment of Warren Hastings by the East India Company as their first Governor General of Bengal in 1773, the Nawabs authority
became restricted. By 1773, British East India company asserted much authority and formed the Bengal Presidency over areas ruled by the Nawabs i.e. the Bengal
subah, along with some other regions and abolished the system of Dual Government. In 1793 (during Nawab Mubarak ud - Daulah's reign), the Nizamat (military
power, civil and criminal justice) was abolished, British East India company thus annexed this former Mughal province as part of their empire and took complete
control of the region, and the Nawabs of Bengal became mere pensioners of the British East India Company. All the Diwan offices except the Diwan Ton were also
abolished.
</item 3>

<item 4>
Graph query row:
organization: East India Company
established_date: 1600
</item 4>

<item 5>
East India Company
During its first century of operation, the focus of the company was trade, not the building of an empire in India. Company interests turned from trade to
territory during the 18th century as the Mughal Empire declined in power and the East India Company struggled with its French counterpart, the French East India
Company (Compagnie française des Indes orientales) during the Carnatic Wars of the 1740s and 1750s. The battles of Plassey and Buxar, in which the British
defeated the Bengali powers, left the company in control of Bengal and a major military and political power in India. In the following decades it gradually
increased the extent of the territories under its control, controlling the majority of the Indian subcontinent either directly or indirectly via local puppet
rulers under the threat of force by its Presidency armies, much of which were composed of native Indian sepoys.
</item 5>

<item 6>
Warren Hastings
Warren Hastings (6 December 1732 – 22 August 1818), an English statesman, was the first Governor of the Presidency of Fort William (Bengal), the head of the
Supreme Council of Bengal, and thereby the first "de facto" Governor-General of India from 1774 to 1785. In 1787, he was accused of corruption and impeached,
but after a long trial, he was acquitted in 1795. He was made a Privy Counsellor in 1814.
</item 6>

<item 7>
Partition of Bengal (1905)
Due to these political protests, the two parts of Bengal were reunited on 12 December 1911. A new partition which divided the province on linguistic, rather
than religious grounds followed, with the Hindi, Oriya and Assamese areas separated to form separate administrative units: Bihar and Orissa Province was created
to the west, and Assam Province to the east. The administrative capital of British India was moved from Calcutta to New Delhi as well.
</item 7>

<item 8>
Queen Victoria
After the Indian Rebellion of 1857, the British East India Company, which had ruled much of India, was dissolved, and Britain's possessions and protectorates on
the Indian subcontinent were formally incorporated into the British Empire. The Queen had a relatively balanced view of the conflict, and condemned atrocities
on both sides. She wrote of "her feelings of horror and regret at the result of this bloody civil war", and insisted, urged on by Albert, that an official
proclamation announcing the transfer of power from the company to the state "should breathe feelings of generosity, benevolence and religious toleration". At
her behest, a reference threatening the "undermining of native religions and customs" was replaced by a passage guaranteeing religious freedom.
</item 8>

<item 9>
British Raj
This system of governance was instituted on 28 June 1858, when, after the Indian Rebellion of 1857, the rule of the British East India Company was transferred
to the Crown in the person of Queen Victoria (who, in 1876, was proclaimed Empress of India). It lasted until 1947, when Britain ′ s Indian Empire was
partitioned into two sovereign dominion states: the Dominion of India (later the Republic of India) and the Dominion of Pakistan (later the Islamic Republic of
Pakistan, the eastern part of which, still later, became the People's Republic of Bangladesh). At the inception of the Raj in 1858, Lower Burma was already a
part of British India; Upper Burma was added in 1886, and the resulting union, Burma, was administered as an autonomous province until 1937, when it became a
separate British colony, gaining its own independence in 1948.
</item 9>

<item 10>
Modern history
The development of New Imperialism saw the conquest of nearly all eastern hemisphere territories by colonial powers. The commercial colonization of India
commenced in 1757, after the Battle of Plassey, when the Nawab of Bengal surrendered his dominions to the British East India Company, in 1765, when the Company
was granted the diwani, or the right to collect revenue, in Bengal and Bihar, or in 1772, when the Company established a capital in Calcutta, appointed its
first Governor-General, Warren Hastings, and became directly involved in governance.
</item 10>
=== END ITEM id=3f6f60e38937034a ===

=== ITEM id=f9fc4882bfb98c96 ===
Gold sentences and facts:
Sentence 0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
  Fact 0.0: WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States.
  Fact 0.1: WDXQ is currently owned by John Timms.
  Fact 0.2: WDXQ is owned through its licensee, Central Georgia Radio LLC.
  Fact 0.3: WDXQ's programming is duplicated by FM translator W244CL.
  Fact 0.4: FM translator W244CL operates at 96.7 MHz.
Sentence 1: Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina. The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in his memory.
  Fact 1.0: Fort Hill is also known as the John C. Calhoun Mansion and Library.
  Fact 1.1: Fort Hill is a National Historic Landmark.
  Fact 1.2: Fort Hill is on the Clemson University campus in Clemson, South Carolina.
  Fact 1.3: Fort Hill was the home of John C. Calhoun from 1825 to 1850.
  Fact 1.4: John C. Calhoun was a leading national politician of his period.
  Fact 1.5: Fort Hill is now a museum and library maintained in John C. Calhoun's memory.
Sentence 2: College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
  Fact 2.0: Clemson University is located in Clemson and has 23,406 students.
  Fact 2.1: University of South Carolina is located in Columbia and has 34,618 students.
  Fact 2.2: Clemson University's school colors are Clemson Orange and Regalia.
  Fact 2.3: University of South Carolina's school colors are Garnet and Black.
  Fact 2.4: Clemson University's nickname is Tigers.
  Fact 2.5: University of South Carolina's nickname is Gamecocks.
  Fact 2.6: Clemson University's mascot is The Tiger and The Tiger Cub.
  Fact 2.7: University of South Carolina's mascot is Cocky.
  Fact 2.8: Clemson University has 5 national championships.
  Fact 2.9: University of South Carolina has 10 national championships.
Sentence 3: In March's Super Tuesday, Kerry won decisive victories in the California, Connecticut, Georgia, Maryland, Massachusetts, New York, Ohio, and Rhode Island primaries and the Minnesota caucuses. Dean, despite having withdrawn from the race two weeks earlier, won his home state of Vermont. Edwards finished only slightly behind Kerry in Georgia, but, failing to win a single state other than South Carolina, chose to withdraw from the presidential race. Sharpton followed suit a couple weeks later. Kuninch did not leave the race officially until July.
  Fact 3.0: In March's Super Tuesday, Kerry won decisive victories in the California primary.
  Fact 3.1: In March's Super Tuesday, Kerry won decisive victories in the Connecticut primary.
  Fact 3.2: In March's Super Tuesday, Kerry won decisive victories in the Georgia primary.
  Fact 3.3: In March's Super Tuesday, Kerry won decisive victories in the Maryland primary.
  Fact 3.4: In March's Super Tuesday, Kerry won decisive victories in the Massachusetts primary.
  Fact 3.5: In March's Super Tuesday, Kerry won decisive victories in the New York primary.
  Fact 3.6: In March's Super Tuesday, Kerry won decisive victories in the Ohio primary.
  Fact 3.7: In March's Super Tuesday, Kerry won decisive victories in the Rhode Island primary.
  Fact 3.8: In March's Super Tuesday, Kerry won decisive victories in the Minnesota caucuses.
  Fact 3.9: Dean withdrew from the race two weeks before Super Tuesday.
  Fact 3.10: Dean won his home state of Vermont even though he had withdrawn from the race.
  Fact 3.11: Edwards finished only slightly behind Kerry in Georgia.
  Fact 3.12: Edwards failed to win a single state other than South Carolina.
  Fact 3.13: Edwards chose to withdraw from the presidential race.
  Fact 3.14: Sharpton followed Edwards' withdrawal a couple weeks later.
  Fact 3.15: Kuninch did not leave the race officially until July.

Retrieved items:
<item 1>
Medical College of Georgia
The Medical College of Georgia (often referred to as MCG) is the flagship medical school of the University System of Georgia, the state's only public medical
school, and one of the top 10 largest medical schools in the United States. Established in 1828 as the Medical Academy of Georgia, MCG is the oldest and
founding school of Augusta University. It is the third - oldest medical school in the Southeast and the 13th oldest in the nation. With 22 departments, it
offers both a Doctor of Medicine (MD) as well as MD - PhD, MD - MPH, and MD - MBA degrees. Its ranking in research is # 83, and its ranking in primary care is
Not Published.
</item 1>

<item 2>
WDXQ
WDXQ (1440 AM) is a radio station licensed to Cochran, Georgia, United States. The station is currently owned by John Timms, through licensee Central Georgia
Radio LLC. The station's programming is duplicated by FM translator W244CL, operating at 96.7 MHz.
</item 2>

<item 3>
Fort Hill (Clemson, South Carolina)
Fort Hill, also known as the John C. Calhoun Mansion and Library, is a National Historic Landmark on the Clemson University campus in Clemson, South Carolina.
The house is significant as the home from 1825-50 of John C. Calhoun, a leading national politician of the period, and is now a museum and library maintained in
his memory.
</item 3>

<item 4>
2004 United States presidential election
The following week, John Edwards won the South Carolina primary and finished a strong second in Oklahoma to Clark. Lieberman dropped out of the campaign the
following day. Kerry dominated throughout February and his support quickly snowballed as he won caucuses and primaries, taking in a string of wins in Michigan,
Washington, Maine, Tennessee, Washington, D.C., Nevada, Wisconsin, Utah, Hawaii, and Idaho. Clark and Dean dropped out during this time, leaving Edwards as the
only real threat to Kerry. Kucinich and Sharpton continued to run despite poor results at the polls.
</item 4>

<item 5>
Clemson–South Carolina rivalry
College comparison Clemson University University of South Carolina Location Clemson Columbia Students 23,406 34,618 School colors Clemson Orange and Regalia
Garnet and Black Nickname Tigers Gamecocks Mascot The Tiger and The Tiger Cub Cocky National Championships 5 10
</item 5>

<item 6>
History of Georgia (U.S. state)
Georgia has had five different capitals in its history. The first was Savannah, the seat of government during British colonial rule, followed by Augusta,
Louisville, Milledgeville, and Atlanta, the capital city from 1868 to the present day. The state legislature has gathered for official meetings in other places,
most often in Macon and especially during the American Civil War.
</item 6>

<item 7>
Georgia (U.S. state)
Density 165 / sq mi (65.4 / km) Ranked 18th Median household income $50,768 (39th) Elevation Highest point Brasstown Bald 4,784 ft (1,458 m) Mean 600 ft (180 m)
Lowest point Atlantic Ocean Sea level Before statehood Province of Georgia Admission to Union January 2, 1788 (4th) Governor Nathan Deal (R) Lieutenant Governor
Casey Cagle (R) Legislature Georgia General Assembly Upper house State Senate Lower house House of Representatives U.S. Senators Johnny Isakson (R) David Perdue
(R) U.S. House delegation 10 Republicans, 4 Democrats (list) Time zone Eastern: UTC − 5 / − 4 ISO 3166 US - GA Abbreviations GA, Ga. Website www.georgia.gov
</item 7>

<item 8>
Doe Hill, Virginia
Doe Hill is an unincorporated community in Highland County, Virginia, United States. Doe Hill is located southwest of the border with West Virginia on State
Route 654. Doe Hill has a post office with ZIP code 24433. The community was named for the great number of does that could be seen in the nearby hills in
earlier times.
</item 8>

<item 9>
Georgia (U.S. state)
State of Georgia Flag Seal Nickname (s): Peach State, Empire State of the South Motto (s): Wisdom, Justice, Moderation State song (s): ``Georgia on My Mind
''Official language English Spoken languages English, Spanish (7.42%) Demonym Georgian Capital (and largest city) Atlanta Largest metro Atlanta metropolitan
area Area Ranked 24th Total 59,425 sq mi (153,909 km) Width 230 miles (370 km) Length 298 miles (480 km)% water 2.6 Latitude 30.356 -- 34.985 ° N Longitude
80.840 -- 85.605 ° W Population Ranked 8th Total 10,310,371 (2016 est.)
</item 9>

<item 10>
Fort Hill High School
Fort Hill High School is a four-year public high school in Cumberland, Maryland, United States, serving 780 students in grades 9 through 12.
</item 10>
=== END ITEM id=f9fc4882bfb98c96 ===

=== ITEM id=0ca686067d197a42 ===
Gold sentences and facts:
Sentence 0: On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
  Fact 0.0: Bank of America announced on January 11, 2008 that it planned to purchase Countrywide Financial for $4.1 billion in stock.
  Fact 0.1: Bank of America Corporation announced on June 5, 2008 that it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation.
  Fact 0.2: On June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders for the planned merger with Bank of America.
  Fact 0.3: Bank of America Corporation completed its purchase of Countrywide Financial Corporation on July 1, 2008.
  Fact 0.4: In 1997, Countrywide spun off Countrywide Mortgage Investment as an independent company called IndyMac Bank.
  Fact 0.5: Federal regulators seized IndyMac on July 11, 2008.
  Fact 0.6: The IndyMac seizure followed a week-long bank run.
Sentence 1: Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major cities.
  Fact 1.0: Boston is an intellectual, technological, and political center.
  Fact 1.1: Boston has lost some important regional institutions.
  Fact 1.2: Boston lost the acquisition of The Boston Globe by The New York Times.
  Fact 1.3: Boston lost local financial institutions to mergers and acquisitions, including FleetBoston Financial.
  Fact 1.4: FleetBoston Financial was acquired by Charlotte-based Bank of America in 2004.
  Fact 1.5: Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati-based Macy's.
  Fact 1.6: Boston has experienced gentrification in the latter half of the 20th century.
  Fact 1.7: Housing prices in Boston have increased sharply since the 1990s.
  Fact 1.8: Living expenses in Boston have risen.
  Fact 1.9: Boston has one of the highest costs of living in the United States.
  Fact 1.10: Boston was ranked the 129th most expensive major city in the world in a 2011 survey of 214 cities.
  Fact 1.11: Despite cost of living issues, Boston ranks high on livability ratings.
  Fact 1.12: Boston ranked 36th worldwide in quality of living in 2011 in a survey of 221 major cities.

Retrieved items:
<item 1>
Boston
Boston is an intellectual, technological, and political center but has lost some important regional institutions, including the acquisition of The Boston Globe
by The New York Times, and the loss to mergers and acquisitions of local financial institutions such as FleetBoston Financial, which was acquired by
Charlotte-based Bank of America in 2004. Boston-based department stores Jordan Marsh and Filene's have both been merged into the Cincinnati–based Macy's. Boston
has experienced gentrification in the latter half of the 20th century, with housing prices increasing sharply since the 1990s. Living expenses have risen, and
Boston has one of the highest costs of living in the United States, and was ranked the 129th most expensive major city in the world in a 2011 survey of 214
cities. Despite cost of living issues, Boston ranks high on livability ratings, ranking 36th worldwide in quality of living in 2011 in a survey of 221 major
cities.
</item 1>

<item 2>
Bank of America Home Loans
Bank of America Home Loans is the mortgage unit of Bank of America. In 2008, Bank of America purchased the failing Countrywide Financial for $4.1 billion. In
2006, Countrywide financed 20% of all mortgages in the United States, at a value of about 3.5% of United States GDP, a proportion greater than any other single
mortgage lender.
</item 2>

<item 3>
RBC Bank
On June 19, 2011, PNC Financial Services agreed to buy RBC Bank USA from Royal Bank of Canada for $3.45 billion. The sale of RBC Bank closed in March 2012. Upon
acquisition, all RBC Bank branches were rebranded as PNC branches and the RBC Bank brand became dormant for US customers.
</item 3>

<item 4>
Bank of America
In 2004, Bank of America announced it would purchase Boston - based bank FleetBoston Financial for $47 billion in cash and stock. By merging with Bank of
America, all of its banks and branches were given the Bank of America logo. At the time of merger, FleetBoston was the seventh largest bank in United States
with $197 billion in assets, over 20 million customers and revenue of $12 billion. Hundreds of FleetBoston workers lost their jobs or were demoted, according to
The Boston Globe.
</item 4>

<item 5>
Tanzania
Countrywide, sued by California Attorney General Jerry Brown for "unfair business practices" and "false advertising" was making high cost mortgages "to
homeowners with weak credit, adjustable rate mortgages (ARMs) that allowed homeowners to make interest-only payments". When housing prices decreased, homeowners
in ARMs then had little incentive to pay their monthly payments, since their home equity had disappeared. This caused Countrywide's financial condition to
deteriorate, ultimately resulting in a decision by the Office of Thrift Supervision to seize the lender.
</item 5>

<item 6>
Cargo 360
On July 30, 2007 Oak Hill Capital Partners acquired Southern Air and merged the two airlines into one, giving birth to Southern Air Holdings, Inc. Consequently,
Cargo 360 was absorbed into Southern Air in January 2008 and ceased operating under its own colors.
</item 6>

<item 7>
We Buy Any Car
We Buy Any Car Limited Type Limited company Industry Automotive industry Headquarters Farnham, Surrey, United Kingdom Number of locations 210 + branches (2015)
Revenue £557m (2014) Owner BCA Market Place PLC Number of employees 386 (2015) Parent BCA Website www.webuyanycar.com
</item 7>

<item 8>
Bank of America Home Loans
On January 11, 2008, Bank of America announced that it planned to purchase Countrywide Financial for $4.1 billion in stock. On June 5, 2008, Bank of America
Corporation announced it had received approval from the Board of Governors of the Federal Reserve System to purchase Countrywide Financial Corporation. Then, on
June 25, 2008, Countrywide announced it had received the approval of 69% of its shareholders to the planned merger with Bank of America. On July 1, 2008, Bank
of America Corporation completed its purchase of Countrywide Financial Corporation. In 1997, Countrywide had spun off Countrywide Mortgage Investment as an
independent company called IndyMac Bank. Federal regulators seized IndyMac on July 11, 2008, after a week - long bank run.
</item 8>

<item 9>
John W. Henry
John William Henry II (born September 13, 1949) is an American businessman and investor and the founder of John W. Henry & Company, an investment management
firm. He is the principal owner of The Boston Globe, the Boston Red Sox and Liverpool Football Club and co-owner of Roush Fenway Racing. In March 2006, Boston
Magazine estimated Henry's net worth at $1.1 billion but noted that his company had recently experienced difficulties. In November 2012, the company announced
that it would stop managing clients' money by the end of the year, and Henry confirmed that total assets under the firm's management had fallen from $2.5
billion in 2006 to less than $100 million as of late 2012. As of July 2017, Forbes estimated his net worth to be $2.6 billion.
</item 9>

<item 10>
The Ritz-Carlton Hotel Company
Blackstone Real Estate Acquisitions of New York bought The Ritz - Carlton Boston at auction for $75 million in February 1998. A month later, Marriott
International of Bethesda, Maryland, acquired the hotel from Blackstone for $100 million. Marriott, which franchises and manages Marriott's 325,000 rooms, then
bought The Ritz - Carlton Hotel Co. and rights to The Ritz - Carlton name worldwide from W.B. Johnson for $290 million in a two - part transaction completed in
1998.
</item 10>
=== END ITEM id=0ca686067d197a42 ===
