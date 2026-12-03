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

This file has 5 items.

=== ITEM id=0f49f462cd4cee32 ===
Gold sentences and facts:
Sentence 0: Kentucky Tavern is a brand of straight bourbon whiskey produced by the Sazerac Company at the Barton Distillery located in Bardstown, Kentucky, who acquired the brand from United Distillers in 1995. The brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky, which entered bankruptcy in 1898 and was purchased by James Thompson in 1901 who renamed the company Glenmore Distillery Company with locations in Owensboro and Louisville, Kentucky. In 1903 The Kentucky Tavern trademark was first registered. Glenmore proved a successful and durable company, its main brand being Kentucky Tavern. It is usually produced as an 80 proof liquor, although a 100 proof is also available.
  Fact 0.0: Kentucky Tavern is a brand of straight bourbon whiskey.
  Fact 0.1: Kentucky Tavern is produced by the Sazerac Company at the Barton Distillery in Bardstown, Kentucky.
  Fact 0.2: The Sazerac Company acquired the Kentucky Tavern brand from United Distillers in 1995.
Sentence 1: Though Brazilians of at least partial African heritage make up a large percentage of the population, few blacks have been elected as politicians. The city of Salvador, Bahia, for instance, is 80% people of color, but voters have not elected a mayor of color. Journalists like to say that US cities with black majorities, such as Detroit and New Orleans, have not elected white mayors since after the civil rights movement, when the Voting Rights Act of 1965 protected the franchise for minorities, and blacks in the South regained the power to vote for the first time since the turn of the 20th century. New Orleans elected its first black mayor in the 1970s. New Orleans elected a white mayor after the widescale disruption and damage of Hurricane Katrina in 2005.
  Fact 1.0: The Kentucky Tavern brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky.
  Fact 1.1: The R. Monarch Distillery entered bankruptcy in 1898.
  Fact 1.2: James Thompson purchased the R. Monarch Distillery in 1901.
  Fact 1.3: James Thompson renamed the company Glenmore Distillery Company.
  Fact 1.4: Glenmore Distillery Company had locations in Owensboro and Louisville, Kentucky.
Sentence 2: The Sazerac is a local New Orleans variation of a cognac or whiskey cocktail, named for the "Sazerac de Forge et Fils" brand of cognac brandy that served as its original main ingredient. The drink is most traditionally a combination of
  Fact 2.0: The Kentucky Tavern trademark was first registered in 1903.
  Fact 2.1: Glenmore was a successful and durable company.
  Fact 2.2: Glenmore's main brand was Kentucky Tavern.
  Fact 2.3: Kentucky Tavern is usually produced as an 80 proof liquor.
  Fact 2.4: A 100 proof Kentucky Tavern is also available.

Retrieved items:
<item 1>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 1>

<item 2>
Eugene P. Ruehlmann
Born in Cincinnati, Ohio, Ruehlmann served in the United States Marine Corps during World War II. Ruehlmann then received his bachelor's degree from the
University of Cincinnati and his law degree from Harvard Law School. He then practiced law. In 1959, Ruehlmann was elected to the Cincinnati City Council and
then served as Mayor of Cincinnati from 1967 to 1971. During his tenure as mayor he oversaw the building of Riverfront Stadium and helped bring the Cincinnati
Bengals to the city. He also made significant efforts to reach out to African American communities in the wake of race riots in 1967. He was a member of the
Republican Party. He died in Cincinnati, Ohio.
</item 2>

<item 3>
Blanton's
Blanton's is a brand of bourbon whiskey produced and marketed by the Sazerac Company. It is distilled in Frankfort, Kentucky at the Buffalo Trace Distillery.
</item 3>

<item 4>
Ohio River
The 1768 Treaty of Fort Stanwix opened Kentucky to colonial settlement and established the Ohio River as a southern boundary for American Indian territory. In
1774, the Quebec Act restored the land east of the Mississippi River and north of the Ohio River to Quebec, in effect making the Ohio the southern boundary of
Canada. This appeased the Canadien British subjects but angered the Thirteen Colonies. Lord Dunmore's War south of the Ohio river also contributed to giving the
land north to Quebec to stop further encroachment of the British colonials on native land. During the American Revolution, in 1776 the British military engineer
John Montrésor created a map of the river showing the strategic location of Fort Pitt, including specific navigational information about the Ohio River's rapids
and tributaries in that area. However, the Treaty of Paris (1783) gave the entire Ohio Valley to the United States.
</item 4>

<item 5>
Lexington, Illinois
Lexington is a city in McLean County, Illinois, United States. The population was 2,060 at the 2010 census. There are two theories regarding the etymology of
the city name. One says it was named for the Battle of Lexington, where General Gridley's father fought. and the other that it was named for the home town of
James Brown, the town's co-founder.
</item 5>

<item 6>
Kirtley, Kentucky
Kirtley is an unincorporated community in Ohio County, Kentucky, United States. Kirtley is located near the Green River in western Ohio County, west-northwest
of Centertown.
</item 6>

<item 7>
Pine Mountain State Resort Park
Pine Mountain State Resort Park is a Kentucky state park located in Bell County, Kentucky, United States. The park opened in 1924 as Kentucky's first state
park. Each spring, the park hosts the annual Kentucky Mountain Laurel Festival, as it has since 1933. A portion of the park is also a legally dedicated nature
preserve by the Office of Kentucky Nature Preserves.
</item 7>

<item 8>
McAfee's Benchmark
McAfee's Benchmark is a brand of Kentucky Straight Bourbon Whiskey produced by the Sazerac Company at its Buffalo Trace Distillery in Frankfort, Kentucky. The
full name of the brand that appears on the bottle is "McAfee's Benchmark Old No. 8 Brand" (with "Benchmark" rendered in much larger letters than the rest). The
primary brand expression is an 80 U.S. proof (40% alcohol by volume) bourbon aged "at least 36 months" according to its label.
</item 8>

<item 9>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 9>

<item 10>
John Breathitt
John Breathitt (September 9, 1786 – February 21, 1834) was the 11th Governor of Kentucky. He was the first Democrat to hold this office and was the second
Kentucky governor to die in office. Shortly after his death, Breathitt County, Kentucky was created and named in his honor.
</item 10>

<item 11>
Warren, Kentucky
Warren is an unincorporated community and coal town in Knox County, Kentucky, United States. It was also known as Cumberland Station.
</item 11>

<item 12>
Kent Free Library
The Kent Free Library is a public Carnegie library located in Kent, Ohio, United States. It is part of the Portage Library Consortium, which includes the
Portage County Library District and Reed Memorial Library in nearby Ravenna and is a school district library associated with the Kent City School District. The
library was established in 1892 as the first use of an 1892 Ohio law that allowed municipalities under 5,000 residents to tax residents for library support.
Initially, the library was housed in a downtown Kent business block. Pittsburgh steel industrialist and philanthropist Andrew Carnegie offered the then-village
of Kent $11,500 for construction of a permanent home for the library in 1901, contingent on a suitable location and voter approval of a tax levy for
maintenance. Kent voters approved the measure and town namesake Marvin Kent donated the land. The library opened at its new location on September 26, 1903. The
library has undergone several expansions since 1903, with the latest expansion occurring in 2004–06.
</item 12>

<item 13>
Kentucky River
The Kentucky River is a tributary of the Ohio River, long, in the U.S. Commonwealth of Kentucky. The river and its tributaries drain much of the central region
of the state, with its upper course passing through the coal-mining regions of the Cumberland Mountains, and its lower course passing through the Bluegrass
region in the north central part of the state. Its watershed encompasses about . It supplies drinking water to about one-sixth of the population of the
Commonwealth of Kentucky.
</item 13>

<item 14>
Robert P. Letcher
Robert Perkins Letcher (February 10, 1788 – January 24, 1861) was a politician and lawyer from the US state of Kentucky. He served as a U.S. Representative,
Minister to Mexico, and the 15th Governor of Kentucky. He also served in the Kentucky General Assembly where he was Speaker of the House in 1837 and 1838. A
strong supporter of the Whig Party, he was a friend of Henry Clay and John J. Crittenden.
</item 14>

<item 15>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 15>

<item 16>
Eagle Tavern (Watkinsville, Georgia)
The Eagle Tavern is one of the earliest surviving structures in Watkinsville, Oconee County, Georgia, United States. The Eagle Tavern was built circa 1801 but
possibly as early as 1794. In the early part of the 19th century, the city of Watkinsville, Georgia was on the frontier of Creek and Cherokee Indian
Territories. The site of the tavern may also have been the site of Fort Edwards, a gathering place for settlers seeking protection from attack by the Creek and
Cherokee. The building housed a hotel until about 1930. The tavern was added to the National Register of Historic Places on 13 May 1970.
</item 16>

<item 17>
David, Kentucky
David is an unincorporated community and coal town in Floyd County, Kentucky, United States along County Route 404. Located in the Appalachian Mountains, it
lies approximately southeast of Lexington. The town was named for David L. Francis, president of Princess Elkhorn Coal Company which originally built and owned
the town. It bears the postal ZIP code 41616. The U.S. Census of 2000 recorded a population of 435.
</item 17>

<item 18>
Kentucky Tavern
Kentucky Tavern is a brand of straight bourbon whiskey produced by the Sazerac Company at the Barton Distillery located in Bardstown, Kentucky, who acquired the
brand from United Distillers in 1995. The brand was originally produced and owned by the R. Monarch Distillery (RD #24, 2nd Dist.) of Owensboro, Kentucky, which
entered bankruptcy in 1898 and was purchased by James Thompson in 1901 who renamed the company Glenmore Distillery Company with locations in Owensboro and
Louisville, Kentucky. In 1903 The Kentucky Tavern trademark was first registered. Glenmore proved a successful and durable company, its main brand being
Kentucky Tavern. It is usually produced as an 80 proof liquor, although a 100 proof is also available.
</item 18>

<item 19>
Thelma, Kentucky
Thelma is an unincorporated community in Johnson County, Kentucky, United States. The community was originally known as Buskirk, after a local family. But, when
the community received its first post office on June 5, 1905, it was renamed Thelma after the daughter of Warren Meek. Meek was a successful pioneer in the
newspaper field in the Big Sandy Valley. B
</item 19>

<item 20>
Fort Mitchell, Kentucky
Fort Mitchell is a home rule-class city in Kenton County, Kentucky, in the United States. The population was 8,207 at the 2010 census.
</item 20>
=== END ITEM id=0f49f462cd4cee32 ===

=== ITEM id=04a6092af494bb97 ===
Gold sentences and facts:
Sentence 0: Thirty nations sent competitors, which was the highest number of participants at a Winter Games. New Zealand and Portugal took part in the Winter Olympic Games for the first time. Australia, Germany, and Japan returned after a 16-year absence. South Korea, Liechtenstein, and Turkey competed in 1948 but did not participate in the 1952 Games.
  Fact 0.0: Thirty nations sent competitors.
  Fact 0.1: Thirty nations was the highest number of participants at a Winter Games.
  Fact 0.2: New Zealand took part in the Winter Olympic Games for the first time.
  Fact 0.3: Portugal took part in the Winter Olympic Games for the first time.
  Fact 0.4: Australia returned after a 16-year absence.
  Fact 0.5: Germany returned after a 16-year absence.
  Fact 0.6: Japan returned after a 16-year absence.
  Fact 0.7: South Korea competed in 1948 but did not participate in the 1952 Games.
  Fact 0.8: Liechtenstein competed in 1948 but did not participate in the 1952 Games.
  Fact 0.9: Turkey competed in 1948 but did not participate in the 1952 Games.
Sentence 1: The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
  Fact 1.0: The Messenger is a 2002 novel by Markus Zusak.
  Fact 1.1: The Messenger won the 2003 Children's Book Council of Australia Book of the Year Award.
Sentence 2: The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
  Fact 2.0: The Book Thief is a 2013 World War II war drama film.
  Fact 2.1: The Book Thief film was directed by Brian Percival.
  Fact 2.2: The Book Thief film stars Geoffrey Rush, Emily Watson, and Sophie Nélisse.
  Fact 2.3: The Book Thief film is based on the 2005 novel The Book Thief by Markus Zusak.
  Fact 2.4: The Book Thief film was adapted by Michael Petroni.
  Fact 2.5: The Book Thief film is about a young girl living with her adoptive German family during the Nazi era.
  Fact 2.6: The young girl is taught to read by her kind-hearted foster father.
  Fact 2.7: The young girl begins borrowing books and sharing them with the Jewish refugee sheltered by her foster parents in their home.
  Fact 2.8: The Book Thief film features a musical score by Oscar-winning composer John Williams.
Sentence 3: Capital punishment in New Zealand first appeared in a codified form when it became a British territory in 1840, and was first employed in 1842. It was last used in 1957, abolished for murder in 1961, and abolished altogether, including for treason, in 1989. During the period that it was in effect, 85 people were executed.
  Fact 3.0: Capital punishment in New Zealand first appeared in a codified form when New Zealand became a British territory in 1840.
  Fact 3.1: Capital punishment in New Zealand was first employed in 1842.
  Fact 3.2: Capital punishment in New Zealand was last used in 1957.
  Fact 3.3: Capital punishment for murder in New Zealand was abolished in 1961.
  Fact 3.4: Capital punishment in New Zealand was abolished altogether, including for treason, in 1989.
  Fact 3.5: During the period that capital punishment was in effect in New Zealand, 85 people were executed.

Retrieved items:
<item 1>
The Book Thief (film)
The Book Thief is a 2013 World War II war drama film directed by Brian Percival and starring Geoffrey Rush, Emily Watson, and Sophie Nélisse. The film is based
on the 2005 novel The Book Thief by Markus Zusak and adapted by Michael Petroni. The film is about a young girl living with her adoptive German family during
the Nazi era. Taught to read by her kind - hearted foster father, the girl begins ``borrowing ''books and sharing them with the Jewish refugee being sheltered
by her foster parents in their home. The film features a musical score by Oscar - winning composer John Williams.
</item 1>

<item 2>
Capital punishment in New Zealand
Capital punishment in New Zealand first appeared in a codified form when it became a British territory in 1840, and was first employed in 1842. It was last used
in 1957, abolished for murder in 1961, and abolished altogether, including for treason, in 1989. During the period that it was in effect, 85 people were
executed.
</item 2>

<item 3>
Ronald Ryan
Ronald Joseph Ryan (21 February 1925 -- 3 February 1967) was the last person to be legally executed in Australia. Ryan was found guilty of shooting and killing
warder George Hodson during an escape from Pentridge Prison, Victoria, in 1965. Ryan's hanging was met with some of the largest public protests in the history
of Australia and led to the end of capital punishment. The death penalty was abolished in 1985.
</item 3>

<item 4>
Arnold Schwarzenegger
Schwarzenegger became a naturalized U.S. citizen on September 17, 1983. Shortly before he gained his citizenship, he asked the Austrian authorities for the
right to keep his Austrian citizenship, as Austria does not usually allow dual citizenship. His request was granted, and he retained his Austrian citizenship.
In 2005, Peter Pilz, a member of the Austrian Parliament from the Austrian Green Party, demanded that Parliament revoke Schwarzenegger's Austrian citizenship
due to his decision not to prevent the executions of Donald Beardslee and Stanley Williams, causing damage of reputation to Austria, where the death penalty has
been abolished since 1968. This demand was based on Article 33 of the Austrian Citizenship Act that states: "A citizen, who is in the public service of a
foreign country, shall be deprived of his citizenship, if he heavily damages the reputation or the interests of the Austrian Republic." Pilz claimed that
Schwarzenegger's actions in support of the death penalty (prohibited in Austria under Protocol 13 of the European Convention on Human Rights) had indeed done
damage to Austria's reputation.
</item 4>

<item 5>
Capital punishment in Ireland
Capital punishment in the Republic of Ireland was abolished in statute law in 1990, having been abolished in 1964 for most offences including ordinary murder.
The last to be executed was Michael Manning, hanged for murder in 1954. All subsequent death sentences, the last handed down in 1985, were commuted by the
President, on the advice of the Government, to terms of imprisonment of up to 40 years. The Twenty - first Amendment of the constitution, passed by referendum
in 2001, prohibits the reintroduction of the death penalty, even during a state of emergency or war. Capital punishment is also forbidden by several human
rights treaties to which the state is a party.
</item 5>

<item 6>
The Book Thief (film)
The Book Thief Theatrical release poster Directed by Brian Percival Produced by Karen Rosenfelt Ken Blancato Screenplay by Michael Petroni Trudy White (novel)
Based on The Book Thief by Markus Zusak Starring Geoffrey Rush Emily Watson Sophie Nélisse Narrated by Roger Allam Music by John Williams Cinematography Florian
Ballhaus Edited by John Wilson Production company Fox 2000 Pictures Sunswept Entertainment Studio Babelsberg TSG Entertainment Distributed by 20th Century Fox
Release date October 3, 2013 (2013 - 10 - 03) (Mill Valley Film Festival) November 27, 2013 (2013 - 11 - 27) (United States) Running time 130 minutes Country
United States Germany Language English German Budget $19 million Box office $76.6 million
</item 6>

<item 7>
Capital gains tax in Australia
A capital gains tax (CGT) was introduced in Australia on 20 September 1985, one of a number of tax reforms by the Hawke / Keating government. The CGT applied
only to assets acquired on or after that date, with gains (or losses) on assets owned on that date, called pre-CGT assets, not being subject to a CGT. In
calculating the capital gain, the cost of assets held for 1 year or more was indexed by the consumer price index (CPI). This meant the part of a gain due to
inflation was not taxed. Indexation was not used if an asset was held for less than 12 months or a sale results in a capital loss. Also, an averaging process
was used to calculate the CGT. 20% of a taxpayer's net capital gain was included in income to calculate the taxpayer's average tax rate, and the rate was then
applied to all the taxpayer's gross income (i.e., including the capital gain in full). So if a large capital gain were to push a taxpayer into a higher tax
bracket in the tax year of sale, the brackets was stretched out, allowing the taxpayer to be taxed at their average tax rate.
</item 7>

<item 8>
Capital punishment in the United States
Other states with long histories of no death penalty include Wisconsin (the only state with only one execution), Rhode Island (although later reintroduced, it
was unused and abolished again), Maine, North Dakota, Minnesota, West Virginia, Iowa, and Vermont. The District of Columbia has also abolished the death
penalty; it was last used in 1957. Oregon abolished the death penalty through an overwhelming majority in a 1964 public referendum but reinstated it in a 1984
joint death penalty/life imprisonment referendum by an even higher margin after a similar 1978 referendum succeeded but was not implemented due to judicial
rulings.
</item 8>

<item 9>
The Messenger (Zusak novel)
The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
</item 9>

<item 10>
Capital punishment in the United States
In New Jersey and Illinois, all death row inmates had their sentences commuted to life in prison without parole when the death penalty repeal bills were signed
into law. In Maryland, Governor Martin O'Malley commuted the state's four remaining death sentences to life in prison without parole in January 2015. While the
bill repealing capital punishment in Connecticut was not retroactive, the Connecticut Supreme Court ruled in 2015 in State v. Santiago that the legislature's
decision to prospectively abolish capital punishment rendered it an offense to "evolving standards of decency," thus commuting the sentences of the 11 men
remaining on death row to life in prison without parole. New Mexico may yet execute two condemned inmates sentenced prior to abolition, and Nebraska has ten
death row inmates who may still be executed despite abolition.
</item 10>
=== END ITEM id=04a6092af494bb97 ===

=== ITEM id=964da53aea458464 ===
Gold sentences and facts:
Sentence 0: The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank (currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years. They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the Governing Council of the ECB". The Executive Board normally meets every Tuesday.
  Fact 0.0: The Executive Board is responsible for the implementation of monetary policy, as defined by the Governing Council.
  Fact 0.1: The Executive Board is responsible for the day-to-day running of the bank.
  Fact 0.2: The Executive Board can issue decisions to national central banks.
  Fact 0.3: The Executive Board may exercise powers delegated to it by the Governing Council.
  Fact 0.4: The Executive Board is composed of the President of the Bank (currently Mario Draghi).
  Fact 0.5: The Executive Board is composed of the Vice-President (currently Vitor Constâncio).
  Fact 0.6: The Executive Board is composed of four other members.
  Fact 0.7: All Executive Board members are appointed for non-renewable terms of eight years.
  Fact 0.8: Executive Board members are appointed from among persons of recognised standing and professional experience in monetary or banking matters.
  Fact 0.9: Executive Board members are appointed by common accord of the governments of the Member States at the level of Heads of State or Government.
  Fact 0.10: Executive Board members are appointed on a recommendation from the Council, after it has consulted the European Parliament and the Governing Council of the ECB.
  Fact 0.11: The Executive Board normally meets every Tuesday.
Sentence 1: The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction of the new headquarters.
  Fact 1.0: The European Central Bank (ECB) is the central bank for the euro.
  Fact 1.1: The ECB administers monetary policy of the eurozone.
  Fact 1.2: The eurozone consists of 19 EU member states.
  Fact 1.3: The eurozone is one of the largest currency areas in the world.
  Fact 1.4: The ECB is one of the world's most important central banks.
  Fact 1.5: The ECB is one of the seven institutions of the European Union listed in the Treaty on European Union (TEU).
  Fact 1.6: The capital stock of the ECB is owned by the central banks of all 28 EU member states.
  Fact 1.7: The Treaty of Amsterdam established the ECB in 1998.
  Fact 1.8: The ECB is headquartered in Frankfurt, Germany.
  Fact 1.9: As of 2015, the President of the ECB is Mario Draghi.
  Fact 1.10: Mario Draghi is former governor of the Bank of Italy.
  Fact 1.11: Mario Draghi is former member of the World Bank.
  Fact 1.12: Mario Draghi is former managing director of the Goldman Sachs international division (2002-2005).
  Fact 1.13: The ECB primarily occupied the Eurotower prior to, and during, the construction of the new headquarters.

Retrieved items:
<item 1>
European Union law
[citation needed] Since Ireland refused to consent to changes in the Treaty of Lisbon 2007, there remains one Commissioner for each of the 28 member states,
including the President and the High Representative for Foreign and Security Policy (currently Federica Mogherini). The Commissioners (and most importantly, the
portfolios they will hold) are bargained over intensively by the member states. The Commissioners, as a block, are then subject to a qualified majority vote of
the Council to approve, and majority approval of the Parliament. The proposal to make the Commissioners be drawn from the elected Parliament, was not adopted in
the Treaty of Lisbon. This means Commissioners are, through the appointment process, the unelected subordinates of member state governments.
</item 1>

<item 2>
European Central Bank
The European Central Bank (ECB; German: Europäische Zentralbank (EZB), French: Banque centrale européenne (BCE)) is the central bank for the euro and
administers monetary policy of the eurozone, which consists of 19 EU member states and is one of the largest currency areas in the world. It is one of the
world's most important central banks and is one of the seven institutions of the European Union (EU) listed in the Treaty on European Union (TEU). The capital
stock of the bank is owned by the central banks of all 28 EU member states. The Treaty of Amsterdam established the bank in 1998, and it is headquartered in
Frankfurt, Germany. As of 2015 the President of the ECB is Mario Draghi, former governor of the Bank of Italy, former member of the World Bank, and former
managing director of the Goldman Sachs international division (2002 -- 2005). The bank primarily occupied the Eurotower prior to, and during, the construction
of the new headquarters.
</item 2>

<item 3>
European Central Bank
The Executive Board is responsible for the implementation of monetary policy (defined by the Governing Council) and the day-to-day running of the bank. It can
issue decisions to national central banks and may also exercise powers delegated to it by the Governing Council. It is composed of the President of the Bank
(currently Mario Draghi), the Vice-President (currently Vitor Constâncio) and four other members. They are all appointed for non-renewable terms of eight years.
They are appointed "from among persons of recognised standing and professional experience in monetary or banking matters by common accord of the governments of
the Member States at the level of Heads of State or Government, on a recommendation from the Council, after it has consulted the European Parliament and the
Governing Council of the ECB". The Executive Board normally meets every Tuesday.
</item 3>

<item 4>
European Central Bank
The European Central Bank had stepped up the buying of member nations debt. In response to the crisis of 2010, some proposals have surfaced for a collective
European bond issue that would allow the central bank to purchase a European version of US Treasury bills. To make European sovereign debt assets more similar
to a US Treasury, a collective guarantee of the member states' solvency would be necessary.[b] But the German government has resisted this proposal, and other
analyses indicate that "the sickness of the euro" is due to the linkage between sovereign debt and failing national banking systems. If the European central
bank were to deal directly with failing banking systems sovereign debt would not look as leveraged relative to national income in the financially weaker member
states.
</item 4>

<item 5>
European Central Bank
From late 2009 a handful of mainly southern eurozone member states started being unable to repay their national Euro-denominated government debt or to finance
the bail-out of troubled financial sectors under their national supervision without the assistance of third parties. This so-called European debt crisis began
after Greece's new elected government stopped masking its true indebtedness and budget deficit and openly communicated the imminent danger of a Greek sovereign
default. Seeing a sovereign default in the eurozone as a shock, the general public, international and European institutions, and the financial community started
to intensively reassess the economic situation and creditworthiness of eurozone states. Those eurozone states being assessed as not financially sustainable
enough on their current path, faced waves of credit rating downgrades and rising borrowing costs including increasing interest rate spreads. As a consequence,
the ability of these states to borrow new money to further finance their budget deficits or to refinance existing unsustainable debt levels was strongly
reduced.
</item 5>

<item 6>
European Central Bank
However, if the debt rescheduling causes losses on loans held by European banks, it weakens the private banking system, which then puts pressure on the central
bank to come to the aid of those banks. Private-sector bond holders are an integral part of the public and private banking system. Another possible response is
for wealthy member countries to guarantee or purchase the debt of countries that have defaulted or are likely to default. This alternative requires that the tax
revenues and credit of the wealthy member countries be used to refinance the previous borrowing of the weaker member countries, and is politically
controversial.
</item 6>

<item 7>
European Central Bank
The primary objective of the European Central Bank, as mandated in Article 2 of the Statute of the ECB, is to maintain price stability within the Eurozone. The
basic tasks, as defined in Article 3 of the Statute, are to define and implement the monetary policy for the Eurozone, to conduct foreign exchange operations,
to take care of the foreign reserves of the European System of Central Banks and operation of the financial market infrastructure under the TARGET2 payments
system and the technical platform (currently being developed) for settlement of securities in Europe (TARGET2 Securities). The ECB has, under Article 16 of its
Statute, the exclusive right to authorise the issuance of euro banknotes. Member states can issue euro coins, but the amount must be authorised by the ECB
beforehand.
</item 7>

<item 8>
President of the European Parliament
President of the European Parliament Logo of the Parliament Flag of the EU Incumbent Antonio Tajani since 17 January 2017 European Parliament Institutions of
the European Union Style Mr. President (When addressed in the Parliament) Status Presiding officer Member of European Parliament Residence Louise Weiss building
Seat Strasbourg, France Appointer European Parliament Term length Two years and six months, renewable once Inaugural holder Paul Henri Spaak / Robert Schuman
Formation 1952 / 1958 Deputy Vice President of the European Parliament Website europarl.europa.eu
</item 8>

<item 9>
European Union law
It appoints the Commissioners and the board of the European Central Bank. The European Court of Justice is the supreme judicial body which interprets EU law,
and develops it through precedent. The Court can review the legality of the EU institutions' actions, in compliance with the Treaties. It can also decide upon
claims for breach of EU laws from member states and citizens.
</item 9>

<item 10>
European Union law
The European Commission is the main executive body of the European Union. Article 17(1) of the Treaty on European Union states the Commission should "promote
the general interest of the Union" while Article 17(3) adds that Commissioners should be "completely independent" and not "take instructions from any
Government". Under article 17(2), "Union legislative acts may only be adopted on the basis of a Commission proposal, except where the Treaties provide
otherwise." This means that the Commission has a monopoly on initiating the legislative procedure, although the Council is the "de facto catalyst of many
legislative initiatives". The Parliament can also formally request the Commission to submit a legislative proposal but the Commission can reject such a
suggestion, giving reasons. The Commission's President (currently an ex-Luxembourg Prime Minister, Jean-Claude Juncker) sets the agenda for the EU's work.
Decisions are taken by a simple majority vote, usually through a "written procedure" of circulating the proposals and adopting if there are no objections.
</item 10>
=== END ITEM id=964da53aea458464 ===

=== ITEM id=0cceb6cd311cb52b ===
Gold sentences and facts:
Sentence 0: Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
  Fact 0.0: Pope John XXIII was born 25 November 1881 and died 3 June 1963.
  Fact 0.1: Pope John Paul II was born 18 May 1920 and died 2 April 2005.
  Fact 0.2: Pope John XXIII and Pope John Paul II reigned as popes of the Roman Catholic Church.
  Fact 0.3: Pope John XXIII and Pope John Paul II were sovereigns of Vatican City.
  Fact 0.4: Pope John XXIII reigned from 1958 to 1963.
  Fact 0.5: Pope John Paul II reigned from 1978 to 2005.
  Fact 0.6: The canonizations of Pope John XXIII and Pope John Paul II were held on 27 April 2014.
  Fact 0.7: Pope Francis made the decision to canonize official on 5 July 2013.
  Fact 0.8: The canonization decision followed the recognition of a miracle attributed to the intercession of Pope John Paul II.
  Fact 0.9: Pope John XXIII was canonized for his merits in opening the Second Vatican Council.
  Fact 0.10: The date of the canonization was assigned on 30 September 2013.
Sentence 1: Princeps pastorum (Latin for 'Prince of the shepherds') is the title of an encyclical letter promulgated by Pope John XXIII on 28 November 1959. It is derived from a biblical passage: I Peter 5:4. In its English translation the letter opens with the phrase "On the day when "the Prince of the shepherds" entrusted to Us His lambs and sheep". It refers to Jesus Christ.
  Fact 1.0: Princeps pastorum is Latin for Prince of the shepherds.
  Fact 1.1: Princeps pastorum is the title of an encyclical letter promulgated by Pope John XXIII on 28 November 1959.
  Fact 1.2: Princeps pastorum is derived from a biblical passage, I Peter 5:4.
  Fact 1.3: In its English translation the letter opens with the phrase 'On the day when the Prince of the shepherds entrusted to Us His lambs and sheep'.
  Fact 1.4: The title refers to Jesus Christ.
Sentence 2: The name Vatican city was first used in the Lateran Treaty, signed on 11 February 1929, which established the modern city - state. The name is taken from Vatican Hill, the geographic location of the state. ``Vatican ''is derived from the name of an Etruscan settlement, Vatica or Vaticum meaning garden, located in the general area the Romans called vaticanus ager,`` Vatican territory''.
  Fact 2.0: The name Vatican city was first used in the Lateran Treaty.
  Fact 2.1: The Lateran Treaty was signed on 11 February 1929.
  Fact 2.2: The Lateran Treaty established the modern city-state.
  Fact 2.3: The name Vatican city is taken from Vatican Hill, the geographic location of the state.
  Fact 2.4: The word Vatican is derived from the name of an Etruscan settlement, Vatica or Vaticum.
  Fact 2.5: Vatica or Vaticum means garden.
  Fact 2.6: The Romans called the area vaticanus ager, meaning Vatican territory.

Retrieved items:
<item 1>
Canonization of Pope John XXIII and Pope John Paul II
Pope John XXIII (25 November 1881 – 3 June 1963) and Pope John Paul II (18 May 1920 – 2 April 2005) reigned as popes of the Roman Catholic Church and the
sovereigns of Vatican City (respectively from 1958 to 1963 and 1978 to 2005). Their canonizations were held on 27 April 2014. The decision to canonize was made
official by Pope Francis on 5 July 2013 following the recognition of a miracle attributed to the intercession of John Paul II, while John XXIII was canonized
for his merits of opening the Second Vatican Council. The date of the canonization was assigned on 30 September 2013.
</item 1>

<item 2>
Vatican City
The name Vatican city was first used in the Lateran Treaty, signed on 11 February 1929, which established the modern city - state. The name is taken from
Vatican Hill, the geographic location of the state. ``Vatican ''is derived from the name of an Etruscan settlement, Vatica or Vaticum meaning garden, located in
the general area the Romans called vaticanus ager,`` Vatican territory''.
</item 2>

<item 3>
Princeps pastorum
Princeps pastorum (Latin for 'Prince of the shepherds') is the title of an encyclical letter promulgated by Pope John XXIII on 28 November 1959. It is derived
from a biblical passage: I Peter 5:4. In its English translation the letter opens with the phrase "On the day when "the Prince of the shepherds" entrusted to Us
His lambs and sheep". It refers to Jesus Christ.
</item 3>

<item 4>
Pope John XXIII
Following the death of Pope Pius XII on 9 October 1958, Roncalli watched the live funeral on his last full day in Venice on 11 October. His journal was
specifically concerned with the funeral and the abused state of the late pontiff's corpse. Roncalli left Venice for the conclave in Rome well aware that he was
papabile,[b] and after eleven ballots, was elected to succeed the late Pius XII, so it came as no surprise to him, though he had arrived at the Vatican with a
return train ticket to Venice.[citation needed]
</item 4>

<item 5>
Flag of Vatican City
The flag of Vatican City was adopted on June 7, 1929, the year Pope Pius XI signed the Lateran Treaty with Italy, creating a new independent state governed by
the Holy See. The Vatican flag is modeled on the 1808 yellow and white flag of the earlier Papal States, to which a papal tiara and keys were later added. The
Vatican (and the Holy See) also refer to it, interchangeably, as the flag of the Holy See.
</item 5>

<item 6>
Egidio Vagnozzi
Egidio Vagnozzi (26 February 1906 – 26 December 1980) was an Italian Cardinal of the Catholic Church. He served as the second president of the Prefecture for
the Economic Affairs of the Holy See from 1968 until his death, and was elevated to the cardinalate in 1967.
</item 6>

<item 7>
Governor of Vatican City
The post of Governor of Vatican City (Governatore dello Stato della Città del Vaticano in Italian) was held by Marchese Camillo Serafini from the foundation of
the state in 1929 until his death in 1952. No successor was appointed, and the post itself was not mentioned in the Fundamental Law of Vatican City State issued
by Pope John Paul II on 26 November 2000, which entered into force on 22 February 2001.
</item 7>

<item 8>
Pope John XXIII
In February 1939, he received news from his sisters that his mother was dying. On 10 February 1939, Pope Pius XI died. Roncalli was unable to see his mother for
the end as the death of a pontiff meant that he would have to stay at his post until the election of a new pontiff. Unfortunately, she died on 20 February 1939,
during the nine days of mourning for the late Pius XI. He was sent a letter by Cardinal Eugenio Pacelli, and Roncalli later recalled that it was probably the
last letter Pacelli sent until his election as Pope Pius XII on 2 March 1939. Roncalli expressed happiness that Pacelli was elected, and, on radio, listened to
the coronation of the new pontiff.
</item 8>

<item 9>
Pope Paul VI
Upon his election to the papacy, Montini took the pontifical name Paul VI (the first to take the name "Paul" since 1605) to indicate a renewed worldwide mission
to spread the message of Christ, following the example of Apostle St. Paul.[citation needed] He re-convened the Second Vatican Council, which was automatically
closed with the death of John XXIII, and gave it priority and direction. After the council had concluded its work, Paul VI took charge of the interpretation and
implementation of its mandates, often walking a thin line between the conflicting expectations of various groups within Catholicism. The magnitude and depth of
the reforms affecting all fields of Church life during his pontificate exceeded similar reform policies of his predecessors and successors. Paul VI was a Marian
devotee, speaking repeatedly to Marian congresses and mariological meetings, visiting Marian shrines and issuing three Marian encyclicals. Following his famous
predecessor Saint Ambrose of Milan, he named Mary as the Mother of the Church during the Second Vatican Council. Paul VI sought dialogue with the world, with
other Christians, other religions, and atheists, excluding nobody.
</item 9>

<item 10>
Pacem in terris
Pacem in terris () was a papal encyclical issued by Pope John XXIII on 11 April 1963 on the rights and obligations of individuals and of the state, as well as
the proper relations between states. It emphasized human dignity and equality among all people, and made mention of issues such as the rights of women, nuclear
non-proliferation, and the United Nations, all of which it endorsed. It was the last encyclical drafted by John XXIII, who had been diagnosed with cancer in
September 1962 and died two months after the encyclical's completion. Biographer Peter Hebblethwaite called it Pope John's "last will and testament". Published
on Holy Thursday, the Pope called it his "Easter gift".
</item 10>
=== END ITEM id=0cceb6cd311cb52b ===

=== ITEM id=9cde3bf0312cf7ed ===
Gold sentences and facts:
Sentence 0: Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
  Fact 0.0: Rosaline Patricia Irorefe Bozimo was born on 1 January 1946.
  Fact 0.1: Rosaline Patricia Irorefe Bozimo is a Nigerian lawyer.
  Fact 0.2: Rosaline Patricia Irorefe Bozimo was appointed Chief Justice of Delta State with effect from 23 March 2003.
  Fact 0.3: Rosaline Patricia Irorefe Bozimo retired on 1 January 2011.
  Fact 0.4: Rosaline Patricia Irorefe Bozimo was succeeded by Honorable Justice Abiodun Smith.
Sentence 1: Esegine Allen (born 28 March 1986), better known by his stage name Orezi, is a Nigerian musician from Delta State. He rose to prominence with his song "Rihanna" in 2013.
  Fact 1.0: Esegine Allen was born on 28 March 1986.
  Fact 1.1: Esegine Allen, better known by his stage name Orezi, is a Nigerian musician from Delta State.
  Fact 1.2: Orezi rose to prominence with his song 'Rihanna' in 2013.

Retrieved items:
<item 1>
Punjab and Haryana High Court
Designation Name Court No Chief Justice Krishna Murari Justice Ajay Kumar Mittal Justice Surya Kant Justice T.P.S. Mann Justice Mahesh Grover Justice Rajesh
Bindal 7 Justice M.M. Singh Bedi 8 Justice A.B. Chaudhari 9 Justice Rakesh Kumar Jain 13 Justice Jaswant Singh 14 Justice Daya Chaudhary 10 Justice Rajan Gupta
50 Justice Ajay Tewari 29 Justice Jitendra Chauhan 12 Justice Augustine George Masih 51 Justice Ritu Bahri 22 Justice Rajiv Narain Raina 25 Justice Tejinder
Singh Dhindsa 53 Justice Gurmeet Singh Sandhawalia 15 Justice Rekha Mittal 21 Justice Inderjit Singh 63 Justice Amol Rattan Singh 55 Justice Anita Chaudhry 58
Justice Fateh Deep Singh 16 Justice Jaspal Singh 23 Justice Surinder Gupta 19 Justice Sudip Ahluwalia 52 Justice Harinder Singh Sidhu 17 Justice Arun Palli 26
Justice Kuldip Singh 20 Justice Lisa Gill 61 Justice B.S.
</item 1>

<item 2>
Nigeria
The new head of state, Ibrahim Babangida, declared himself president and commander in chief of the armed forces and the ruling Supreme Military Council. He set
1990 as the official deadline for a return to democratic governance. Babangida's tenure was marked by a flurry of political activity: he instituted the
International Monetary Fund's Structural Adjustment Program (SAP) to aid in the repayment of the country's crushing international debt, which most federal
revenue was dedicated to servicing. He enrolled Nigeria in the Organisation of the Islamic Conference, which aggravated religious tensions in the country.
</item 2>

<item 3>
Mostyn Hanger
Sir (John) Mostyn Hanger (3 January 190811 August 1980) was a judge in the Australian state of Queensland, rising to become Chief Justice and Administrator of
the state.
</item 3>

<item 4>
Richard Bowie
Bowie served as chief judge of the Maryland Court of Appeals from 1861 to 1867. In 1863, he was detained by Confederate general J.E.B. Stuart near Rockville,
Maryland, but was released soon thereafter. He later served as chief judge of the sixth judicial circuit of Maryland, and as such also an associate judge of the
court of appeals of Maryland, from November 7, 1871 until his death near Rockville. He is interred in Rockville Cemetery.
</item 4>

<item 5>
Justice, West Virginia
Justice is a census-designated place in Mingo County, West Virginia, United States. Justice is located on U.S. Route 52 southeast of Gilbert. Justice has a post
office with ZIP code 24851. As of the 2010 census, its population was 412.
</item 5>

<item 6>
Rule of law
All government officers of the United States, including the President, the Justices of the Supreme Court, state judges and legislators, and all members of
Congress, pledge first and foremost to uphold the Constitution. These oaths affirm that the rule of law is superior to the rule of any human leader. At the same
time, the federal government has considerable discretion: the legislative branch is free to decide what statutes it will write, as long as it stays within its
enumerated powers and respects the constitutionally protected rights of individuals. Likewise, the judicial branch has a degree of judicial discretion, and the
executive branch also has various discretionary powers including prosecutorial discretion.
</item 6>

<item 7>
Supreme Court of India
Supreme court judges retire at the age of 65. However, there have been suggestions from the judges of the Supreme Court of India to provide for a fixed term for
the judges including the Chief Justice of India.
</item 7>

<item 8>
States of Nigeria
A Nigerian State is a federated political entity, which shares sovereignty with the Federal Government of Nigeria, There are 36 States in Nigeria, which are
bound together by a federal agreement. There is also a territory called the Federal Capital Territory (FCT), which is not a state, but a territory, under the
direct control of the Federal Government. The States are further divided into a total of 774 Local Government Areas. Under the Nigerian Constitution, states
have the power to ratify constitutional amendments.
</item 8>

<item 9>
Julio Maglione
Julio César Maglione (born November 14, 1935 in Montevideo, Uruguay) is a member of the International Olympic Committee (IOC) from Uruguay. He has been an IOC
member since 1996.
</item 9>

<item 10>
President of Sierra Leone
As the head of the executive branch of the Sierra Leone government, the president implements laws passed by parliament. The president has influence, especially
over members of the party of the President in the legislative branch of Parliament. The president constitutionally appoints judges of the Sierra Leone Judicial
branch, including judges of the high court, the court of appeals and the Supreme Court. The president heads a Cabinet of ministers, which must be approved by
the Parliament. The president is the most famous, the most powerful, and the most influential person in the Government of Sierra Leone. The President of Sierra
Leone is addressed as His Excellency. The current President of Sierra Leone is Rt. Brigadier Julius Maada Bio.
</item 10>

<item 11>
Chief Justice of the United States
The Chief Justice of the United States is the chief judge of the Supreme Court of the United States. As such, he is head of the United States federal court
system, which functions as the judicial branch of the nation's federal government. The Chief Justice is one of nine Supreme Court justices; the other eight have
the title Associate Justice.
</item 11>

<item 12>
1880 New York state election
The 1880 New York state election was held on November 2, 1880, to elect the Chief Judge of the New York Court of Appeals, as well as all members of the New York
State Assembly.
</item 12>

<item 13>
Bartholomew Dillon
Sir Bartholomew Dillon (died 1533) was a leading Irish judge of the sixteenth century who held the offices of Chief Baron of the Irish Exchequer and Chief
Justice of the King's Bench in Ireland.
</item 13>

<item 14>
Opuwo
Opuwo is the capital of the Kunene Region in north-western Namibia. The town is situated about 720 km north-northwest from the capital Windhoek, and has a
population of 7,500.
</item 14>

<item 15>
Joseph Abiodun Adetiloye
Joseph Abiodun Adetiloye (Odo-Owa, Ekiti State, 25 December 1929 - Odo-Owa, Ekiti State, 14 December 2012) was the former Primate of the Church of Nigeria. He
was married briefly for 11 months, until his wife's death in 1968; they had a son.
</item 15>

<item 16>
Ekulu River
The River Ekulu is a long river and the largest body of water in the city of Enugu in Enugu State, southeastern Nigeria, and it originates in the same city as
well.
</item 16>

<item 17>
Jasti Chelameswar
Jasti Chelameswar (born 23 June 1953) was a judge of the Supreme Court of India. He retired on 22 June 2018 as the second most senior Supreme court judge.
Earlier, he was the Chief Justice of the High Court of Kerala and Gauhati High Court. He was also one of the 4 judges who held a controversial press conference
against the Chief Justice of India, Dipak Misra.
</item 17>

<item 18>
Fidelia Njeze
Fidelia Akuabata Njeze (born 8 June 1964) is the current Nigerian Ambassador to Switzerland and Liechtenstein. Njeze was previously appointed Nigerian minister
of Aviation on 6 April 2010, when Acting President Goodluck Jonathan announced his new cabinet. Before that appointment, she served as Minister of State for
Agriculture and Water Resources and also Minister of State for Defence in the cabinet of late President Umaru Yar'Adua.
</item 18>

<item 19>
Supreme Court of India
As per the Constitution, as held by the court in the Three Judges' Cases -- (1982, 1993, 1998), a judge is appointed to the Supreme Court by the President of
India on the recommendation of the collegium -- a closed group of the Chief Justice of India, the four most senior judges of the court and the senior-most judge
hailing from the high court of a prospective appointee. This has resulted in a Memorandum of Procedure being followed, for the appointments.
</item 19>

<item 20>
R. Banumathi
R. Banumathi (born 20 July 1955) is a judge of the Supreme Court of India. She is from Tamil Nadu and the sixth woman to be a Judge of the Indian Supreme Court.
Earlier, she had served as the Chief Justice of Jharkhand High Court and judge at Madras High Court.
</item 20>

<item 21>
Indian High Courts Act 1861
In every High Court, there is a Chief Justice and many other judges whose number is defined by the President of India.
</item 21>

<item 22>
Festus Olabode Ola
Festus Olabode Ola (born 12 November 1956) was elected Senator for Ekiti Central constituency of Ekiti State, Nigeria, taking office on 30 June 2009. He is a
member of the Action Congress (AC) party.
</item 22>

<item 23>
Chief Justice of India
Article 124 (4) of Constitution of India lays down the procedure for removal of a Judge of Supreme Court which is applicable to Chief Justice as well. Once
appointed, the Chief Justice remains in the office until the age of 65 years. He can be removed only through a process of impeachment by Parliament as follows:
</item 23>

<item 24>
Nigeria
Nigeria is divided into thirty-six states and one Federal Capital Territory, which are further sub-divided into 774 Local Government Areas (LGAs). The plethora
of states, of which there were only three at independence, reflect the country's tumultuous history and the difficulties of managing such a heterogeneous
national entity at all levels of government. In some contexts, the states are aggregated into six geopolitical zones: North West, North East, North Central,
South East, South South, and South West.
</item 24>

<item 25>
Not Too Young To Run
The bill was first read at Nigeria's House of Representatives and was passed with votes of (86 - 10) in Senate on July 26, 2017 and 261 - 23 in House of
Representatives on July 27, 2017. The bill passed first and second reading in Nigeria's Parliament and was presented to Committee on Constitutional Review. For
any constitutional amendments to become a law in Nigeria, the amendments needed to be presented to all the House of Assemblies of 36 states of federation and
not less than 24 states are expected to vote Yes to the amendments. It was reported by 33 house of assemblies in Nigeria voted Yes, except Zamfara, Lagos and
Kano. The bill was rejected by Taraba State of Assembly initially, but, was reversed after the group made a press release inaugurating the Taraba House of
Assembly into the Hall of Shame. On February 16, 2018, the conveners gave the Nigeria Parliaments and their president 30days ultimatum to conclude the processes
of passage and signing of the bill into law.
</item 25>

<item 26>
States of Nigeria
Date Events Map 1960 - 1963 At the time of independence in 1960, Nigeria was a Federal State of three Regions: Northern, Western, and Eastern. Additionally,
provinces, which were a legacy of colonial times, remained extant until they were abolished in 1976. 1963 - 1967 In 1963, two provinces were detached from the
Western Region to form the new Mid-Western Region. 1967 - 1976 In 1967, the regions were replaced by 12 states due to a military decree; only the former
Mid-Western Region escaped division, and formed a single state following the restructuring. From 1967 to 1970 the areas of Mid-Western State and the Eastern
Region attempted to secede, as a nation called Biafra during the Nigerian civil war. 1976 - 1987 In 1976, seven new states were created, making 19 altogether.
1987 - 1991 During this period, there were 21 states and later, Abuja, the Federal Capital Territory. 1991 - 1996 During this period, there were 30 states and
the Federal Capital Territory.
</item 26>

<item 27>
United States district court
As of 2010, there were 678 authorized district court judgeships. A study put forth by Brennan Center for Justice at New York University of Law found that under
the Obama administration and especially in the year 2009 there have been a ``uniquely high ''number of vacancies in Federal Court, averaging 60 or more from the
years 2009 to 2013. The Obama administration has blamed Senate Republicans for opposing (and therefore, not confirming) presidential nominations, while the
Republicans say Obama has been slow to nominate.
</item 27>

<item 28>
Esther Ibanga
Esther Ibanga (born 31 March 1961) is a Nigerian pastor and founder of the "Women Without Walls Initiative". She won the 32nd Niwano Peace Prize for promoting
peace among people of different ethnic groups and religions in Jos, Nigeria.
</item 28>

<item 29>
Samuel Estreicher
Samuel Estreicher (born 1948) is Dwight D. Opperman Professor of Law at New York University School of Law, director of its Center for Labor and Employment and
co-director of its Institute of Judicial Administration. He has published scores of articles and several books on labor law, employment law, employment
discrimination law, U.S. foreign relations law, international law, and Supreme Court decisionmaking.
</item 29>

<item 30>
Rosaline Bozimo
Rosaline Patricia Irorefe Bozimo (born 1 January 1946) is a Nigerian lawyer who was appointed Chief Justice of Delta State with effect from 23 March 2003. She
retired on 1 January 2011 and was succeeded by Honorable Justice Abiodun Smith.
</item 30>

<item 31>
2015 Nigerian general election
General elections were held in Nigeria on 28 and 29 March 2015, the fifth quadrennial election to be held since the end of military rule in 1999. Voters elected
the President and members to the House of Representatives and the Senate. The incumbent president, Goodluck Jonathan sought his second and final term.
</item 31>

<item 32>
Chief Judge of Rivers State
As of 2016, Adama Lamikanra is currently the acting Chief Judge of Rivers State. She is preceded by Daisy W. Okocha, the first woman to ever serve in that
office.
</item 32>

<item 33>
Bart Magunda Katureebe
Bart Magunda Katureebe is a Ugandan judge and the Chief Justice of Uganda. He was appointed to that position on 5 March 2015. Before that, he was a justice of
the Supreme Court of Uganda.
</item 33>

<item 34>
Abuja
Abuja (/ əˈbuːdʒə /) is the capital city of Nigeria located in the centre of the country within the Federal Capital Territory (FCT). It is a planned city and
was built mainly in the 1980s, replacing the country's most populous city of Lagos as the capital on 12 December 1991. Abuja's geography is defined by Aso Rock,
a 400 - metre (1,300 ft) monolith left by water erosion. The Presidential Complex, National Assembly, Supreme Court and much of the city extend to the south of
the rock. Zuma Rock, a 792 - metre (2,598 ft) monolith, lies just north of the city on the road to Kaduna State.
</item 34>

<item 35>
Orezi
Esegine Allen (born 28 March 1986), better known by his stage name Orezi, is a Nigerian musician from Delta State. He rose to prominence with his song "Rihanna"
in 2013.
</item 35>

<item 36>
List of sitting judges of the Supreme Court of India
This is a list of judges of the Supreme Court of India, the highest court in the Republic of India. The list is ordered according to seniority. There are
currently 25 judges (including Chief Justice of India) against a maximum possible strength of 31. As per the Constitution of India, judges of the Supreme Court
retire at age 65.
</item 36>

<item 37>
Michael J. Barron
Michael J. Barron (born 1933) is the former chief judge of the Milwaukee County Circuit Court and a former member of the Wisconsin State Assembly.
</item 37>

<item 38>
Friday Osanebi
Friday Ossai Osanebi (born August 7, 1980) is a Nigerian and a member of the Delta State House of Assembly the Lawmaker representing Ndokwa East Local
Government Constituency in the State House of Assembly.
</item 38>

<item 39>
Abubakar Ibn Umar Garba
Abubakar Ibn Umar Garbai El-Kanemi of Borno (born 1957) is the Shehu, or traditional ruler, of the Borno Emirate in northeast Nigeria.
</item 39>

<item 40>
Myron Orfield
Myron Orfield (born July 27, 1961) is an American law professor at the University of Minnesota, director of its Institute on Metropolitan Opportunity, and a
former non-resident senior fellow at the Brookings Institution. He has been called "the most influential social demographer in America's burgeoning regional
movement." Orfield teaches and writes in the fields of civil rights, state and local government, state and local finance, land use, questions of regional
governance, and the legislative process. He is known for developing a classification scheme for U.S. suburbs (based on stage of development, social stress and
fiscal capacity), documenting suburban racial change and resegregation, and for developing innovative regional land use, public finance, and governmental
reforms. He is a former member of the Minnesota Legislature, having served in both the state house (1991-2001) and senate (2001-2003) and is the younger brother
of Gary Orfield, a political scientist at UCLA.
</item 40>

<item 41>
Prote Poker
Prote Poker (born 1952) is a former Utshmau (chief) of the Mushuau Innu First Nation in the Canadian province of Newfoundland and Labrador, who served between
2007 and 2010. He was selected by the Mushuau Innu in May 2007, replacing the incumbent Utshmau Simon Pokue. He championed an alcohol ban in the community,
which was approved in 2008. He was defeated by Simeon Tshakapesh when he ran for re-election in March 2010. He and others later launched a lawsuit alleging that
the election was tainted, including the use of alcohol to buy votes. Tshakapesh denied the allegations.
</item 41>

<item 42>
Jeju (woreda)
Jeju is one of the woredas in the Oromia Region of Ethiopia. Part of the Arsi Zone, Jeju is bordered by Dodotana Sire to the west, the Misraq Shewa Zone to the
north, Merti to the east, and Sude to the south. Its administrative centre is Arboye, located 168 kilometres southeast of Addis Ababa. Other towns in this
woreda include Bolo.
</item 42>

<item 43>
Amaimo
Amaimo is an autonomous rural town located in Imo State, southeastern Nigeria. It is located near the city of Owerri. Amaimo is located in the North East of
Ikeduru Local Government Area. It is bounded on the North by Ehime in Mbano LGA, on the South and East by Ugiri-Ike and Ahiazu in Mbaise; on the North-West by
Inyishi and Eziama in Ikeduru LGA and on the South-West by Amakaohia Ikeduru.
</item 43>

<item 44>
Ore Run
Ore Run is a tributary of Sullivan Branch in Sullivan County, Pennsylvania, in the United States. It is approximately long and flows through Davidson Township.
Its watershed has an area of . The stream has a low pH and poor water quality. The main rock formations in the area are the Huntley Mountain Formation and the
Burgoon Sandstone. The main soil associations in the vicinity of the stream are the Deep-Wellsboro-Oquaga association, and the Oquaga association.
</item 44>

<item 45>
House of Representatives (Nigeria)
The current House of Representatives, formed following elections held in April 2015, has a total of 360 members who are elected in single - member
constituencies using the simple majority (or first - past - the - post) system. Members serve four - year terms. The Speaker of the Nigerian House of
Representatives is the presiding officer of the house.
</item 45>

<item 46>
Nigeria
Nigeria is often referred to as the "Giant of Africa", owing to its large population and economy. With approximately 182 million inhabitants, Nigeria is the
most populous country in Africa and the seventh most populous country in the world. Nigeria has one of the largest populations of youth in the world. The
country is viewed as a multinational state, as it is inhabited by over 500 ethnic groups, of which the three largest are the Hausa, Igbo and Yoruba; these
ethnic groups speak over 500 different languages, and are identified with wide variety of cultures. The official language is English. Nigeria is divided roughly
in half between Christians, who live mostly in the southern part of the country, and Muslims in the northern part. A minority of the population practise
religions indigenous to Nigeria, such as those native to Igbo and Yoruba peoples.
</item 46>

<item 47>
Jonathan Lippman
Jonathan Lippman (born May 19, 1945) is an American jurist who served as Chief Judge of the New York Court of Appeals from 2009 through 2015. He is currently Of
Counsel in the Litigation & Trial Department of Latham & Watkins’ New York office.
</item 47>

<item 48>
Nigeria
Nigeria is often referred to as the ``Giant of Africa '', owing to its large population and economy. With 186 million inhabitants, Nigeria is the most populous
country in Africa and the seventh most populous country in the world. Nigeria has the third - largest youth population in the world, after India and China, with
more than 90 million of its population under age 18. The country is viewed as a multinational state as it is inhabited by over 500 ethnic groups, of which the
three largest are the Hausa, Igbo and Yoruba; these ethnic groups speak over 500 different languages and are identified with a wide variety of cultures. The
official language is English. Nigeria is divided roughly in half between Christians, who live mostly in the southern part of the country, and Muslims, who live
mostly in the north. A minority of the population practise religions indigenous to Nigeria, such as those native to the Igbo and Yoruba ethnicities.
</item 48>

<item 49>
Flora Shaw, Lady Lugard
Flora Louise Shaw, DBE (born 19 December 1852 -- 25 January 1929), was a British journalist and writer. She is credited with having coined the name ``Nigeria
''.
</item 49>

<item 50>
Abuja
Abuja (/ əˈbuːdʒə /) is the capital city of Nigeria located in the centre of the country within the Federal Capital Territory (FCT). It is a planned city and
was built mainly in the 1980s, replacing the country's most populous city of Lagos as the capital on 12 December 1991. Abuja's geography is defined by Aso Rock,
a 400 - metre (1,300 ft) monolith left by water erosion. The Presidential Complex, National Assembly, Supreme Court and much of the city extend to the south of
the rock. Zuma Rock, a 792 - metre (2,598 ft) monolith, lies just north of the city on the expressway to Kaduna.
</item 50>
=== END ITEM id=9cde3bf0312cf7ed ===
