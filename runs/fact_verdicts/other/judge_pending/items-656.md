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

This file has 4 items.

=== ITEM id=1b69d1decf947012 ===
Gold sentences and facts:
Sentence 0:  It was the first election for Governor of Maine, taking place after Maine separated from Massachusetts and was recognized as a state on March 15, 1820.
  Fact 0.0: The election was the first election for Governor of Maine.
  Fact 0.1: The election took place after Maine separated from Massachusetts.
  Fact 0.2: Maine was recognized as a state on March 15, 1820.
Sentence 1:  Maine's separation from Massachusetts came as a result of The Missouri Compromise.
  Fact 1.0: Maine's separation from Massachusetts came as a result of The Missouri Compromise.
Sentence 2:  This election saw the virtually unanimous election of William King, the man most chiefly responsible for the push for Maine statehood.
  Fact 2.0: The election saw the virtually unanimous election of William King.
  Fact 2.1: William King was the man most chiefly responsible for the push for Maine statehood.
Sentence 3: William King (February 9, 1768June 17, 1852) was an American merchant, shipbuilder, army officer, and statesman from Bath, Maine.
  Fact 3.0: William King was born February 9, 1768.
  Fact 3.1: William King died June 17, 1852.
  Fact 3.2: William King was an American merchant.
  Fact 3.3: William King was an American shipbuilder.
  Fact 3.4: William King was an American army officer.
  Fact 3.5: William King was an American statesman.
  Fact 3.6: William King was from Bath, Maine.

Retrieved items:
<item 1>
Compromise of 1790
The Compromise of 1790 was a compromise between Alexander Hamilton on the one hand and Thomas Jefferson and James Madison whereby Hamilton won the decision for
the national government to take over and pay the state debts, while Jefferson and Madison obtained the national capital (District of Columbia) for the South.

 The compromise resolved the deadlock in Congress.

 Southerners were blocking the assumption of state debts by the treasury, thereby destroying the Hamiltonian program for building a fiscally strong nation
state.

 Northerners rejected the proposal, much desired by Virginians, to locate the permanent national capital on the Virginia-Maryland border.

 The compromise made possible the passage of the Residence and Funding (Assumption) Acts in July and August 1790.

 Historian Jacob Cooke says it is, "generally regarded as one of the most important bargains in American history, ranking just below the better known Missouri
Compromise and the Compromise of 1850."
</item 1>

<item 2>
Maine gubernatorial election, 1820
The 1820 Maine gubernatorial election took place on April 3, 1820.

 It was the first election for Governor of Maine, taking place after Maine separated from Massachusetts and was recognized as a state on March 15, 1820.

 Maine's separation from Massachusetts came as a result of The Missouri Compromise.

 This election saw the virtually unanimous election of William King, the man most chiefly responsible for the push for Maine statehood.

 He had no opponents.
</item 2>

<item 3>
Anti-Nebraska movement
The Anti-Nebraska movement was a political alignment in the United States formed in opposition to the Kansas-Nebraska Act of 1854 and to its repeal of the
Missouri Compromise provision forbidding slavery in U.S. territories north of latitude 36° 30' N.

 (At the time, the name "Nebraska" could loosely refer to areas west of the Missouri River.)
</item 3>

<item 4>
History of the New Jersey State Constitution
Originally, the state of New Jersey was a single British colony, the Province of New Jersey.

 After the English Civil War, Charles II assigned New Jersey as a proprietary colony to be held jointly by Sir George Carteret and John Berkeley, 1st Baron
Berkeley of Stratton.

 Eventually, the collection of land fees, or quit-rents, from colonists proved inadequate for colonial profitability.

 Sir George Carteret sold his share of the colony to the Quakers in 1673.

 Following the sale, the land was divided into East and West Jersey.

 In 1681, West Jersey adopted a constitution.

 In 1683, East Jersey adopted one as well.

 In 1702, the colonies were united again under Anne, Queen of Great Britain, and adopted a constitution in 1776.
</item 4>

<item 5>
Elective Governor Acts of 1968
The Elective Governor Acts of 1968 are a pair of acts passed by the 90th United States Congress in 1968, which provide for the Governor of the U.S. Virgin
Islands and the Governor of Guam to be popularly elected, rather than appointed as they had been up to that point.

 The two acts are individually titled the Virgin Islands Elective Governor Act (Pub.L.

 90-496, 82 Stat.

 837, passed 23 August 1968) and the Guam Elective Governor Act (Pub.L.

 90-497, 82 Stat.

 842, passed 1 September 1968).

 The impetus for the acts came from extensive lobbying efforts by both Guamanians and Virgin Islanders.

 The Guam Legislature, led by Speaker Antonio Borja Won Pat, had begun lobbying Congress for popular elections in 1962.

 In the Virgin Islands, the act stemmed from the recommendations of the territory's first Constitutional Convention in 1964–5, which included the popular
election of the governor.

 The acts were seen as a breakthrough for political reform both in Guam and the Virgin Islands.
</item 5>

<item 6>
Dred Scott
Dred Scott (c. 1799 – September 17, 1858) was an enslaved African American man in the United States who unsuccessfully sued for his freedom and that of his wife
and their two daughters in the "Dred Scott v. Sandford" case of 1857, popularly known as the "Dred Scott Decision".

 Scott claimed that he and his wife should be granted their freedom because they had lived in Illinois and the Wisconsin Territory for four years, where slavery
was illegal.

 The United States Supreme Court decided 7–2 against Scott, finding that neither he nor any other person of African ancestry could claim citizenship in the
United States, and therefore Scott could not bring suit in federal court under diversity of citizenship rules.

 Moreover, Scott's temporary residence outside Missouri did not bring about his emancipation under the Missouri Compromise, which the court ruled
unconstitutional as it would "improperly deprive Scott's owner of his legal property".
</item 6>

<item 7>
1st Virginia State Regiment
The 1st Virginia State Regiment was a regiment of Virginia Militia that fought during the American Revolutionary War.

 The regiment was authorized by the General Assembly of the Commonwealth of Virginia in December 1776 as a force of regular troops for the Commonwealth's
defense.

 In 1777, Virginia had difficulty meeting its quota for the regular line of the Continental Army.

 As a result, in July 1777 under the command of Colonel George Gibson, the regiment began a march North to temporarily join the Continental Army in the
Philadelphia Campaign.

 In January 1778, the Virginia General Assembly passed an act directing that the 1st Virginia State Regiment "now in Continental service, be continued in said
service instead of the Ninth Virginia Regiment, made prisoners by the enemy in the Battle of Germantown."

 The regiment camped at Valley Forge in the winter of 1777-78 and at Middlebrook in the winter of 1778-79 and participated in the Battle of Monmouth.

 The regiment remained in the service of the Continental Army until late 1779 when redeployed Virginia.
</item 7>

<item 8>
William King (governor)
William King (February 9, 1768June 17, 1852) was an American merchant, shipbuilder, army officer, and statesman from Bath, Maine.

 A proponent of statehood for Maine, he became its first governor when it separated from Massachusetts in 1820.
</item 8>

<item 9>
Ross Winans
Ross Winans (1796–1877) was an American inventor, mechanic, and builder of locomotives and railroad machinery.

 He is also noted for design of pioneering cigar-hulled ships.

 Winans, one of the United States' first multi-millionaires, was involved in national and state politics, a southern-sympathizer and was a vehement "states'
rights" advocate.

 His outspoken anti-federal stance as a member of the Maryland House of Delegates, the lower chamber of the General Assembly, (state legislature) led to his
temporary arrest on board a Baltimore and Ohio Railroad train returning from an early session of the legislature held in the western Maryland town of Frederick
to avoid the Union Army-occupied state capital of Annapolis in April–May, 1861, to consider the possibilities of state secession, during the early decisive
period of the American Civil War.

 Winans was related to James McNeill Whistler through marriage (Whistler's brother George married Winans' daughter Julia).
</item 9>

<item 10>
List of current United States first spouses
In the United States, the first spouse (first lady for women, first gentleman for men) is the term used to refer to the spouse of a chief executive - that is,
of the spouse of the President of the United States (the First Lady of the United States and the First Gentleman of the United States) and the spouses of the
governors of the 50 U.S. states and U.S. territories (Guam, Northern Mariana Islands, Puerto Rico, American Samoa, and the United States Virgin Islands) and the
spouse of the mayor of the District of Columbia.

 (The spouses of many mayors are often called the "first lady" or "first gentleman" of the city as well, and the use of the terms sometimes extends even to the
spouses of college presidents).
</item 10>

<item 11>
Moses Grandy
Moses Grandy (  1786 - unknown), was an African-American author, abolitionist, and, for more than the first four decades of his life, an enslaved person.

 At eight years of age he became the property of his playmate, James Grandy and two years later he was hired out for work.

 The monies Moses earned were collected and held until James Grandy turned 21.

 Grandy helped build the Great Dismal Swamp Canal and learned how to navigate boats.

 It was that skill that led him to be made commander of several boats that traveled the canal and Pasquotank River, transporting merchandise from Elizabeth
City, North Carolina to Norfolk, Virginia.

 The position allowed him to be better fed, shod and dressed.

 Able to keep a portion of his earnings, Grandy arranged to buy his freedom twice and twice his owners kept the money and held him in slavery.

 An arrangement was made for an honorable man to buy him and Grandy earned the money to buy his freedom a third time, this time successfully.
</item 11>

<item 12>
George McMillin
George Johnson McMillin (November 25, 1889 – August 29, 1983 ) was a United States Navy Rear Admiral who served as the 38th and final Naval Governor of Guam.

 He graduated from the United States Naval Academy in 1911 and served as an officer during four separate conflicts: World War I, the occupation of the Dominican
Republic, the United States occupation of Veracruz, and World War II.

 He served on the staff of both the Naval Academy and the Naval War College as well.

 He is most remembered as the commander who surrendered Guamanian forces to a much larger Japanese force during the First Battle of Guam, only the second battle
of World War II involving the United States.

 He had previously evacuated all but one civilian American citizen from the island and attempted to rebuild defenses after a strong typhoon devastated the
island the year before.

 On December 8, 1941, Japanese forces invaded Guam and McMillin surrendered two days later.

 He spent the rest of the war at various Japanese prisoner of war camps.
</item 12>

<item 13>
Louisa Adams
Louisa Catherine Johnson Adams (February 12, 1775 – May 15, 1852), wife of John Quincy Adams, was First Lady of the United States from 1825 to 1829.

 The daughter of the American Consul in London, she was the first First Lady to be born outside the United States, or outside areas that were later to become
part of the United States, such as the Thirteen Colonies – a distinction that would not be replicated until 192 years later by Melania Trump.
</item 13>

<item 14>
Missouri Compromise
The Missouri Compromise is the title generally attached to the legislation passed by the 16th United States Congress on May 8, 1820.

 The measures provided for the admission of Maine as a state along with Missouri as a slave state, thus maintaining the balance of power between North and
South.

 As part of the compromise, slavery was prohibited North of the 36°30′ parallel, excluding Missouri.

 President James Monroe signed the legislation on April 6, 1820.
</item 14>

<item 15>
Pottawatomie massacre
The Pottawatomie massacre occurred during the night of May 24 and the morning of May 25, 1856.

 In reaction to the sacking of Lawrence, Kansas by pro-slavery forces, John Brown and a band of abolitionist settlers—some of them members of the Pottawatomie
Rifles—killed five settlers north of Pottawatomie Creek in Franklin County, Kansas.

 This was one of the many bloody episodes in Kansas preceding the American Civil War, which came to be known collectively as Bleeding Kansas.

 Bleeding Kansas was largely brought about by the Missouri Compromise and the Kansas–Nebraska Act.
</item 15>

<item 16>
History of the United States Republican Party
The Republican Party, also commonly called the GOP (for "Grand Old Party"), is one of the world's oldest extant political parties.

 It is the second oldest existing political party in the United States after its primary rival, the Democratic Party.

 It emerged in 1854 to combat the Kansas–Nebraska Act, an act that dissolved the terms of the Missouri Compromise and allowed slave or free status to be decided
in the territories by popular sovereignty.

 The Party had almost no presence in the Southern United States, but by 1858 in the North it had enlisted former Whigs and former Free Soil Democrats to form
majorities in nearly every Northern state.
</item 16>

<item 17>
Henry Smith Lane
Henry Smith Lane (February 24, 1811 – June 19, 1881) was a United States Representative, Senator, and the 13th Governor of Indiana; he was by design the
shortest-serving Governor of Indiana, having made plans to resign the office should his party take control of the Indiana General Assembly and elect him to the
United States Senate.

 He held that office for only two days, and was known for his opposition to slavery.

 A Whig until the party collapsed, he supported compromise with the south.

 He became an early leader in the Republican Party starting in 1856 serving as the president of the first party convention, delivering its keynote address, and
was influential in the nomination of Abraham Lincoln.

 With the repeal of the Missouri Compromise, he became a full-fledged
</item 17>

<item 18>
John Bowman (pioneer)
Col. John (Johannes) Bowman (17 December 1738 – May 4, 1784) was an 18th-century American pioneer, colonial militia officer and sheriff, the first appointed in
Lincoln County, Kentucky.

 In 1781 he also presided as a justice of the peace over the first county court held in Kentucky.

 The first county-lieutenant and military governor of Kentucky County during the American Revolutionary War, Col. Bowman also, served in the American
Revolution, many times, second in command to General George Rogers Clark, during the Illinois Campaign, which, at the time, doubled the size of the United
States.
</item 18>

<item 19>
Province of New Jersey
The Province of New Jersey was one of the Middle Colonies of Colonial America and became the U.S. state of New Jersey in 1776.

 The province had originally been settled by Europeans as part of New Netherland, but came under English rule after the surrender of Fort Amsterdam in 1664,
becoming a proprietary colony.

 The English then renamed the province after the Isle of Jersey in the English Channel.

 The Dutch Republic reasserted control for a brief period in 1673–1674.

 After that it consisted of two political divisions, East Jersey and West Jersey, until they were united as a royal colony in 1702.

 The original boundaries of the province were slightly larger than the current state, extending into a part of the present state of New York, until the border
was finalized in 1773.
</item 19>

<item 20>
Parallel 36°30′ north
The parallel 36°30′ north is a circle of latitude that is 36 and one-half degrees north of the equator of the Earth.

 This parallel of latitude is particularly significant in the history of the United States as the line of the Missouri Compromise, which was used to divide the
prospective slave and free states west of the Mississippi River, with the exception of Missouri, which is mostly north of this parallel.
</item 20>
=== END ITEM id=1b69d1decf947012 ===

=== ITEM id=7b41609955dc3e46 ===
Gold sentences and facts:
Sentence 0: Ex parte Young, 209 U.S. 123 (1908) , is a United States Supreme Court case that allows suits in federal courts against officials acting on behalf of states of the union to proceed despite the State's Sovereign immunity, when the State acted unconstitutionally.
  Fact 0.0: Ex parte Young is a United States Supreme Court case.
  Fact 0.1: Ex parte Young is cited as 209 U.S. 123.
  Fact 0.2: Ex parte Young is dated 1908.
  Fact 0.3: Ex parte Young allows suits in federal courts against officials acting on behalf of states of the union.
  Fact 0.4: Ex parte Young allows such suits to proceed despite the state's sovereign immunity.
  Fact 0.5: Ex parte Young allows such suits when the state acted unconstitutionally.
Sentence 1:  The case was a test of the separation of church and state with respect to education.
  Fact 1.0: The Ex parte Young case was a test of the separation of church and state.
  Fact 1.1: The test of church and state separation in the Ex parte Young case concerned education.

Retrieved items:
<item 1>
Criminal law in the Waite Court
During the tenure of Morrison Waite as Chief Justice of the Supreme Court of the United States (March 4, 1874 through March 23, 1888), the Supreme Court heard
an unprecedented volume and frequency of criminal cases.

 In just fourteen years, the Court heard 106 criminal cases, almost as many cases as the Supreme Court had heard in the period from its creation to the
appointment of Waite as Chief Justice.
</item 1>

<item 2>
Forest Grove School District v. T. A.
Forest Grove School District v. T. A., 557 U.S. 230 (2009), is a case in which the United States Supreme Court held that the Individuals with Disabilities
Education Act (IDEA) authorizes reimbursement for private special education services when a public school fails to provide a "free appropriate public education"
(FAPE) and the private school placement is appropriate, regardless of whether the child previously received special education services through the public
school.
</item 2>

<item 3>
Safford Unified School District v. Redding
Safford Unified School District v. Redding, 557 U.S. 364 (2009) , was a United States Supreme Court case in which the Court held that a strip search of a middle
schooler violated the Fourth Amendment to the United States Constitution where the school lacked reasons to suspect either that the drugs (Ibuprofen) presented
a danger or that they were concealed in her underwear.

 The court also held, however, that because this was not clearly established law prior to the court's decision, the officials involved were shielded from
liability by qualified immunity.
</item 3>

<item 4>
Bethel School District v. Fraser
Bethel School District v. Fraser, 478 U.S. 675 (1986), was a landmark decision by the United States Supreme Court involving free speech in public schools.

 High school student Matthew Fraser was suspended from school in the Bethel School District for making a speech including sexual double entendres at a school
assembly.

 The Supreme Court held that his suspension did not violate the First Amendment.
</item 4>

<item 5>
Ex parte Endo
Ex parte Endo, or Ex parte Mitsuye Endo, 323 U.S. 283 (1944), was a United States Supreme Court ex parte decision handed down on December 18, 1944, in which the
Justices unanimously ruled that the U.S. government could not continue to detain a citizen who was "concededly loyal" to the United States.

 Although the Court did not touch on the constitutionality of the exclusion of people of Japanese ancestry from the West Coast—which they had found not to
violate citizen rights in their "Korematsu v. United States" decision on the same date—the Endo ruling nonetheless led to the reopening of the West Coast to
Japanese Americans after their incarceration in camps across the U.S. interior during World War II.
</item 5>

<item 6>
Idaho v. Coeur d'Alene Tribe of Idaho
Idaho v. Coeur d'Alene Tribe of Idaho, 521 U.S. 261 (1997), was a United States Supreme Court case in which the Court held that the Coeur d'Alene Tribe could
not maintain an action against the state of Idaho to press its claim to Lake Coeur d'Alene due to the state's Eleventh Amendment immunity from suit,
notwithstanding the exception recognized in "Ex parte Young".

 The case was an important precedent for aboriginal title in the United States and sovereign immunity in the United States.
</item 6>

<item 7>
Seminole Tribe of Florida v. Florida
Seminole Tribe of Florida v. Florida, 517 U.S. 44 (1996) , was a United States Supreme Court case which held that Article One of the U.S. Constitution did not
give the United States Congress the power to abrogate the sovereign immunity of the states that is further protected under the Eleventh Amendment.

 Such abrogation is permitted where it is necessary to enforce the rights of citizens guaranteed under the Fourteenth Amendment as per "Fitzpatrick v. Bitzer"
427 U.S. 445 (1976).

 The case also held that the doctrine of "Ex parte Young", 209 U.S. 123 (1908), which allows state officials to be sued in their official capacity for
prospective injunctive relief, was inapplicable under these circumstances, because any remedy was limited to the one that Congress had provided.
</item 7>

<item 8>
Minersville School District v. Gobitis
Minersville School District v. Gobitis, 310 U.S. 586 (1940) , was a decision by the Supreme Court of the United States involving the religious rights of public
school students under the First Amendment to the United States Constitution.

 The Court ruled that public schools could compel students—in this case, Jehovah's Witnesses—to salute the American Flag and recite the Pledge of Allegiance
despite the students' religious objections to these practices.

 This decision led to increased persecution of Witnesses in the United States.

 The Supreme Court overruled this decision a mere three years later, in "West Virginia State Board of Education v. Barnette", 319 U.S. 624 (1943).
</item 8>

<item 9>
Criminal law in the Chase Court
The Chase Court (1864–1873) issued thirty-five opinions in criminal cases over nine years, at a significantly higher rate than the Marshall Court or Taney Court
before it.

 Notable such cases include "Ex parte Milligan" (1866), "Pervear v. Massachusetts" (1866), "Ex parte McCardle" (1867, 1869), "Ex parte Yerger" (1868), and
"United States v. Kirby" (1868).
</item 9>

<item 10>
Abington School District v. Schempp
Abington School District v. Schempp, 374 U.S. 203 (1963) , was a United States Supreme Court case in which the Court decided 8–1 in favor of the respondent,
Edward Schempp, and declared school-sponsored Bible reading in public schools in the United States to be unconstitutional.

 The Chief Justice of the Supreme Court during this case was Earl Warren.
</item 10>

<item 11>
Gravel v. United States
Gravel v. United States, 408 U.S. 606 (1972), was a case regarding the protections offered by the Speech or Debate Clause of the United States Constitution.

 In the case, the Supreme Court of the United States held that the privileges and immunities of the Constitution's Speech or Debate Clause enjoyed by members of
Congress also extend to Congressional aides, but not to activity outside the legislative process.
</item 11>

<item 12>
Criminal law in the Waite Court
Notable cases include "United States v. Cruikshank" (1875), "United States v. Reese" (1875), "Reynolds v. United States" (1878), "Wilkerson v. Utah" (1879), the
"Trade-Mark Cases" (1879), "Strauder v. West Virginia" (1880), "Pace v. Alabama" (1883), "United States v. Harris" (1883), "Ex parte Crow Dog" (1883), "Hurtado
v. California" (1884), "Clawson v. United States" (1885), "Yick Wo v. Hopkins" (1886), "United States v. Kagama" (1886), "Ker v. Illinois" (1886), and "Mugler
v. Kansas" (1887).
</item 12>

<item 13>
Chy Lung v. Freeman
Chy Lung v. Freeman, 92 U.S. 275 (1876) was a United States Supreme Court case where the Supreme Court ruled that the power to set rules surrounding
immigration, and to manage foreign relations, rested with the United States Federal Government, rather than with the states.

 The case has been cited in other Supreme Court cases related to government authority on matters relating to immigration policy and immigration enforcement,
most recently in "Arizona v. United States" (2012).
</item 13>

<item 14>
Cedar Rapids Community School Dist. v. Garret F.
Cedar Rapids Community School District v. Garret F., 526 U.S. 66 (1999) , was a United States Supreme Court case in which the Court ruled that the related
services provision in the Individuals with Disabilities Education Act (IDEA) required public school districts to fund "continuous, one-on-one nursing care for
disabled children" despite arguments from the school district concerning the costs of the services."

 The judges relied heavily on Irving Independent School Dist.

 v. Tatro, 468 U. S. 883 (1984).

 Under the Court's reading of the IDEA's relevant provisions, medical treatments such as suctioning, ventilator checks, catheterization, and others which can be
administered by non-physician personnel come within the parameters of the special education law's related services.

 Disability advocates considered the Court decision to be a "substantial victory for families of children with disabilities."

 Amendments were made in the Education Flexibility Partnership Act of 1999 to increase IDEA funding as a result of the case.
</item 14>

<item 15>
Dannel McCollum
Dannel McCollum was the mayor of Champaign, Illinois from 1987-1999.

 He is the author of the book "The Lord Was Not on Trial" about his mother Vashti McCollum's landmark 1948 Supreme Court case McCollum v. Board of Education,
which struck down religious education in public schools.

 He also wrote the book "Remembering Champaign County".
</item 15>

<item 16>
Owasso Independent School District v. Falvo
Owasso Independent School District v. Falvo, 534 U.S. 426 (2002) , was a case in which the United States Supreme Court held in favor of the school district that
students scoring each other's tests and calling out the grades do not violate the Family Educational Rights and Privacy Act of 1974 (FERPA).

 Justice Kennedy wrote the opinion for the unanimous court.

 Justice Scalia wrote a concurring opinion in which he agreed with the ruling, but took issue with parts of Kennedy's opinion.
</item 16>

<item 17>
Duncan v. Kahanamoku
Duncan v. Kahanamoku, 327 U.S. 304 (1946), was a decision by the United States Supreme Court.

 It is often associated with the Japanese exclusion cases ("Hirabayashi v. United States", "Korematsu v. United States" and "Ex parte Endo") because it involved
wartime curtailment of fundamental civil liberties under the aegis of military authority, though in this case neither the plaintiff nor the nominal defendant
were Japanese.
</item 17>

<item 18>
McCollum v. Board of Education
McCollum v. Board of Education, 333 U.S. 203 (1948), was a landmark 1948 United States Supreme Court case related to the power of a state to use its
tax-supported public school system to aid religious instruction.

 The case was a test of the separation of church and state with respect to education.
</item 18>

<item 19>
Elk Grove Unified School District v. Newdow
Elk Grove Unified School District v. Newdow, 542 U.S. 1 (2004), was a case decided by the U.S. Supreme Court.

 The lawsuit, originally filed as Newdow v. United States Congress, Elk Grove Unified School District, et al. in 2000, led to a 2002 ruling by the United States
Court of Appeals for the Ninth Circuit that the words "under God" in the Pledge of Allegiance are an endorsement of religion and therefore violate the
Establishment Clause of the First Amendment to the United States Constitution.

 After an initial decision striking the congressionally added "one nation under God" language, [Newdow v. U.S. Congress, 292 F.3d 597 (9th Cir.

 2002), the superseding opinion on denial of rehearing en banc was more limited, holding that compelled recitation of the language by school teachers to
students was invalid.

 [328 F.3d 466 (9th Cir.

 2003).
</item 19>

<item 20>
Ex parte Young
Ex parte Young, 209 U.S. 123 (1908) , is a United States Supreme Court case that allows suits in federal courts against officials acting on behalf of states of
the union to proceed despite the State's Sovereign immunity, when the State acted unconstitutionally.
</item 20>
=== END ITEM id=7b41609955dc3e46 ===

=== ITEM id=9b6fb9a81bcb7c80 ===
Gold sentences and facts:
Sentence 0: Club Owner ( s ) Estimated combined net worth Source of wealth Arsenal ( more information ) E. Stanley Kroenke ( 67.05 % ) Alisher Usmanov ( 30.04 % ) 15 ! $22.4 B Kroenke Sports Enterprises Metal and mining , investment Bournemouth Maxim Demin ( 75 % ) PEAK6 Investments ( 25 % ) Petrochemicals trading Seven Developments Brighton & Hove Albion Tony Bloom ( 75.61 % ) 12 ! $1.7 B Online Gambling , Real Estate , Property , Land Development & Investments Burnley Mike Garlick ( 49.3 % ) John Banaszkiewicz ( 27.55 % ) 18 ! $80 M -- - Michael Bailey Associates Freight Investor Services Chelsea ( more information ) Roman Abramovich 03 ! $9.3 B Oil and industry Crystal Palace Steve Parish Martin Long Joshua Harris David S. Blitzer Jeremy Hosking Stephen Browett 15 ! $65 M $100 M $3.2 B $1.3 B $250 M $110 M Tag Worldwide Churchill Insurance Apollo Global Management Blackstone Group Marathon Asset Management Farr Vintners Everton ( more information ) Farhad Moshiri ( 49.9 % ) Bill Kenwright CBE Jon Woods 15 ! $2.3 B Steel and energy Theatre production Planet Hollywood Ocean Software Huddersfield Town Dean Hoyle 09 ! $475 M Card Factory Leicester City The Srivaddhanaprabha Family 10 ! $4.9 B King Power International Group Liverpool ( more information ) John W. Henry 11 ! $2.5 B Fenway Sports Group Manchester City ( more information ) Mansour bin Zayed Al Nahyan ( 87 % ) China Media Capital ( 13 % ) 01 ! $44 B Oil and industry investment Government Manchester United ( more information ) The Glazer Family 06 ! $4.9 B First Allied Corporation , Tampa Bay Buccaneers Newcastle United ( more information ) Mike Ashley 04 ! $3.3 B Sports Direct International Southampton Gao Jisheng ( 80 % ) Katharina Liebherr ( 20 % ) 07 ! $3.9 B + Lander Sports Development Co Ltd Inheritance Stoke City The Coates Family 08 ! $3.1 B Bet365 Swansea City Stephen Kaplan & Jason Levien ( 68 % ) Swansea City Supporters Trust ( 21.1 % ) -- - -- - Memphis Grizzlies and D.C. United Investment trust Tottenham Hotspur ( more information ) Joe Lewis ( 70.6 % of 85 % holding company ) Daniel Levy ( 29.4 % of 85 % holding company ) 05 ! $5.6 B -- - Tavistock Group ENIC Group Watford Gino Pozzo -- - Businessman West Bromwich Albion ( more information ) Guochuan Lai ( 87.8 % ) 18 ! $6.2 B Investment West Ham United ( more information ) David Sullivan ( 51.1 % ) David Gold ( 35.1 % ) Straumur Investment Bank ( 10 % ) 13 ! $520 M $325 M -- - Daily Sport , Sunday Sport Gold Group International Straumur Investment Bank
  Fact 0.0: Arsenal's owner E. Stanley Kroenke holds 67.05% of the club.
  Fact 0.1: Arsenal's owner Alisher Usmanov holds 30.04% of the club.
  Fact 0.2: Arsenal's estimated combined owner net worth is $22.4 B.
  Fact 0.3: Arsenal's owners' source of wealth is metal and mining and investment.
  Fact 0.4: Kroenke Sports Enterprises is listed for Arsenal.
  Fact 0.5: Bournemouth's owner Maxim Demin holds 75% of the club.
  Fact 0.6: Bournemouth's owner PEAK6 Investments holds 25% of the club.
  Fact 0.7: Bournemouth's source of wealth is petrochemicals trading.
  Fact 0.8: Seven Developments is listed for Bournemouth.
  Fact 0.9: Brighton & Hove Albion's owner Tony Bloom holds 75.61% of the club.
  Fact 0.10: Brighton & Hove Albion's owner net worth is $1.7 B.
  Fact 0.11: Brighton & Hove Albion's source of wealth is online gambling, real estate, property, land development and investments.
  Fact 0.12: Burnley's owner Mike Garlick holds 49.3% of the club.
  Fact 0.13: Burnley's owner John Banaszkiewicz holds 27.55% of the club.
  Fact 0.14: Burnley's estimated combined owner net worth is $80 M.
  Fact 0.15: Burnley's sources of wealth are Michael Bailey Associates and Freight Investor Services.
  Fact 0.16: Chelsea's owner is Roman Abramovich.
  Fact 0.17: Chelsea's owner net worth is $9.3 B.
  Fact 0.18: Chelsea's source of wealth is oil and industry.
  Fact 0.19: Crystal Palace's owners are Steve Parish, Martin Long, Joshua Harris, David S. Blitzer, Jeremy Hosking and Stephen Browett.
  Fact 0.20: Crystal Palace's owners' net worths are listed as $65 M, $100 M, $3.2 B, $1.3 B, $250 M and $110 M.
  Fact 0.21: Crystal Palace's sources of wealth are listed as Tag Worldwide, Churchill Insurance, Apollo Global Management, Blackstone Group, Marathon Asset Management and Farr Vintners.
  Fact 0.22: Everton's owner Farhad Moshiri holds 49.9% of the club.
  Fact 0.23: Everton's owners include Bill Kenwright CBE and Jon Woods.
  Fact 0.24: Everton's estimated combined owner net worth is $2.3 B.
  Fact 0.25: Everton's sources of wealth are steel and energy, theatre production, Planet Hollywood and Ocean Software.
  Fact 0.26: Huddersfield Town's owner is Dean Hoyle.
  Fact 0.27: Huddersfield Town's owner net worth is $475 M.
  Fact 0.28: Huddersfield Town's source of wealth is Card Factory.
  Fact 0.29: Leicester City's owner is The Srivaddhanaprabha Family.
  Fact 0.30: Leicester City's owner net worth is $4.9 B.
  Fact 0.31: Leicester City's source of wealth is King Power International Group.
  Fact 0.32: Liverpool's owner is John W. Henry.
  Fact 0.33: Liverpool's owner net worth is $2.5 B.
  Fact 0.34: Liverpool's source of wealth is Fenway Sports Group.
  Fact 0.35: Manchester City's owner Mansour bin Zayed Al Nahyan holds 87% of the club.
  Fact 0.36: Manchester City's owner China Media Capital holds 13% of the club.
  Fact 0.37: Manchester City's owner net worth is $44 B.
  Fact 0.38: Manchester City's sources of wealth are oil and industry investment and government.
  Fact 0.39: Manchester United's owner is The Glazer Family.
  Fact 0.40: Manchester United's owner net worth is $4.9 B.
  Fact 0.41: Manchester United's sources of wealth are First Allied Corporation and Tampa Bay Buccaneers.
  Fact 0.42: Newcastle United's owner is Mike Ashley.
  Fact 0.43: Newcastle United's owner net worth is $3.3 B.
  Fact 0.44: Newcastle United's source of wealth is Sports Direct International.
  Fact 0.45: Southampton's owner Gao Jisheng holds 80% of the club.
  Fact 0.46: Southampton's owner Katharina Liebherr holds 20% of the club.
  Fact 0.47: Southampton's owner net worth is $3.9 B.
  Fact 0.48: Southampton's source of wealth is Lander Sports Development Co Ltd and inheritance.
  Fact 0.49: Stoke City's owner is The Coates Family.
  Fact 0.50: Stoke City's owner net worth is $3.1 B.
  Fact 0.51: Stoke City's source of wealth is Bet365.
  Fact 0.52: Swansea City's owners Stephen Kaplan and Jason Levien hold 68% of the club.
  Fact 0.53: Swansea City's Supporters Trust holds 21.1% of the club.
  Fact 0.54: Swansea City's sources of wealth are Memphis Grizzlies, D.C. United and investment trust.
  Fact 0.55: Tottenham Hotspur's owner Joe Lewis holds 70.6% of the 85% holding company.
  Fact 0.56: Tottenham Hotspur's owner Daniel Levy holds 29.4% of the 85% holding company.
  Fact 0.57: Tottenham Hotspur's owner net worth is $5.6 B.
  Fact 0.58: Tottenham Hotspur's sources of wealth are Tavistock Group and ENIC Group.
  Fact 0.59: Watford's owner is Gino Pozzo.
  Fact 0.60: Watford's owner is described as a businessman.
  Fact 0.61: West Bromwich Albion's owner Guochuan Lai holds 87.8% of the club.
  Fact 0.62: West Bromwich Albion's owner net worth is $6.2 B.
  Fact 0.63: West Bromwich Albion's source of wealth is investment.
  Fact 0.64: West Ham United's owner David Sullivan holds 51.1% of the club.
  Fact 0.65: West Ham United's owner David Gold holds 35.1% of the club.
  Fact 0.66: West Ham United's owner Straumur Investment Bank holds 10% of the club.
  Fact 0.67: West Ham United's owners' net worths are listed as $520 M and $325 M.
  Fact 0.68: West Ham United's sources of wealth are Daily Sport, Sunday Sport, Gold Group International and Straumur Investment Bank.
Sentence 1: Club Owner ( s ) Estimated combined net worth ( £ m ) Source of wealth Aston Villa ( more information ) Dr. Tony Xia $1.2 B ! $1.2 B Recon Group Barnsley Patrick Cryne 14 ! $40 M iSOFT Birmingham City ( more information ) Paul Suen ( 60.78 % ) Wang Lei ( 5.28 % ) Carson Yeung ( 6.51 % ) 21 ! $570 M Birmingham International Holdings Bolton Wanderers Eddie Davies CBE 13 ! $52 M Strix Brentford Matthew Benham ( 96 % ) Bristol City Stephen Lansdown 01 ! $1.9 B Hargreaves Lansdown Burton Albion Ben Robinson Cardiff City Vincent Tan ( 51 % ) 01 ! $820 M Berjaya Group Derby County Mel Morris $520 M King Fulham ( more information ) Shahid Khan 09 ! $8.9 B Flex - N-Gate Corp ( automobile parts manufacturer ) Hull City The Allam Family 15 ! $325 M Allam Marine Ipswich Town Marcus Evans 02 ! $825 M Marcus Evans Group Leeds United Andrea Radrizzani Eleonora Sports Ltd Aser Group Company Middlesbrough Steve Gibson 10 ! $260 M Bulkhaul Limited Millwall John Berylson Richard Smith 11 ! $175 M Chestnut Hill Ventures Norwich City ( more information ) Delia Smith and Michael Wynn - Jones ( 53 % ) Michael Foulger ( 15 % ) 20 ! $30 M Food industry Publishing Poultry Nottingham Forest Evangelos Marinakis 21 ! $650 M Owner of Olympiacos F.C. Preston North End Trevor Hemmings CVO ( 51.4 % ) 02 ! $720 M Blackpool Tower , horse racing , investment , Northern Trust , Sportech Queens Park Rangers ( more information ) Tony Fernandes ( 66 % ) Lakshmi Mittal ( 33 % ) 03 ! $345 M $16.4 B Air Asia , Tune Group ArcelorMittal Reading ( more information ) Narin Niruttinanon ( 50 % ) Sasima Srivikorn ( 25 % ) Sumrith Thanakarnjanasuth ( 25 % ) Sheffield United Abdullah bin Musa'ed ( 50 % ) 03 ! $155 M Property Oil Sheffield Wednesday Dejphon Chansiri Thai Union Group Sunderland Ellis Short 09 ! $2.9 B Lone Star Funds , Skibo Castle Wolverhampton Wanderers Fosun International ( parent company ) Guo Guangchang ( co-owner of Fosun ) $6.2 B Investment
  Fact 1.0: Aston Villa's owner is Dr. Tony Xia.
  Fact 1.1: Aston Villa's owner net worth is $1.2 B.
  Fact 1.2: Aston Villa's source of wealth is Recon Group.
  Fact 1.3: Barnsley's owner is Patrick Cryne.
  Fact 1.4: Barnsley's owner net worth is $40 M.
  Fact 1.5: Barnsley's source of wealth is iSOFT.
  Fact 1.6: Birmingham City's owners are Paul Suen (60.78%), Wang Lei (5.28%) and Carson Yeung (6.51%).
  Fact 1.7: Birmingham City's estimated combined owner net worth is $570 M.
  Fact 1.8: Birmingham City's source of wealth is Birmingham International Holdings.
  Fact 1.9: Bolton Wanderers' owner is Eddie Davies CBE.
  Fact 1.10: Bolton Wanderers' owner net worth is $52 M.
  Fact 1.11: Bolton Wanderers' source of wealth is Strix.
  Fact 1.12: Brentford's owner Matthew Benham holds 96% of the club.
  Fact 1.13: Bristol City's owner is Stephen Lansdown.
  Fact 1.14: Bristol City's owner net worth is $1.9 B.
  Fact 1.15: Bristol City's source of wealth is Hargreaves Lansdown.
  Fact 1.16: Burton Albion's owner is Ben Robinson.
  Fact 1.17: Cardiff City's owner Vincent Tan holds 51% of the club.
  Fact 1.18: Cardiff City's owner net worth is $820 M.
  Fact 1.19: Cardiff City's source of wealth is Berjaya Group.
  Fact 1.20: Derby County's owner is Mel Morris.
  Fact 1.21: Derby County's owner net worth is $520 M.
  Fact 1.22: Fulham's owner is Shahid Khan.
  Fact 1.23: Fulham's owner net worth is $8.9 B.
  Fact 1.24: Fulham's source of wealth is Flex-N-Gate Corp, an automobile parts manufacturer.
  Fact 1.25: Hull City's owner is The Allam Family.
  Fact 1.26: Hull City's owner net worth is $325 M.
  Fact 1.27: Hull City's source of wealth is Allam Marine.
  Fact 1.28: Ipswich Town's owner is Marcus Evans.
  Fact 1.29: Ipswich Town's owner net worth is $825 M.
  Fact 1.30: Ipswich Town's source of wealth is Marcus Evans Group.
  Fact 1.31: Leeds United's owners are Andrea Radrizzani, Eleonora Sports Ltd and Aser Group Company.
  Fact 1.32: Middlesbrough's owner is Steve Gibson.
  Fact 1.33: Middlesbrough's owner net worth is $260 M.
  Fact 1.34: Middlesbrough's source of wealth is Bulkhaul Limited.
  Fact 1.35: Millwall's owners are John Berylson and Richard Smith.
  Fact 1.36: Millwall's owner net worth is $175 M.
  Fact 1.37: Millwall's source of wealth is Chestnut Hill Ventures.
  Fact 1.38: Norwich City's owners Delia Smith and Michael Wynn-Jones hold 53% of the club.
  Fact 1.39: Norwich City's owner Michael Foulger holds 15% of the club.
  Fact 1.40: Norwich City's owner net worth is $30 M.
  Fact 1.41: Norwich City's sources of wealth are food industry, publishing and poultry.
  Fact 1.42: Nottingham Forest's owner is Evangelos Marinakis.
  Fact 1.43: Nottingham Forest's owner net worth is $650 M.
  Fact 1.44: Nottingham Forest's owner is also owner of Olympiacos F.C.
  Fact 1.45: Preston North End's owner Trevor Hemmings CVO holds 51.4% of the club.
  Fact 1.46: Preston North End's owner net worth is $720 M.
  Fact 1.47: Preston North End's sources of wealth are Blackpool Tower, horse racing, investment, Northern Trust and Sportech.
  Fact 1.48: Queens Park Rangers' owner Tony Fernandes holds 66% of the club.
  Fact 1.49: Queens Park Rangers' owner Lakshmi Mittal holds 33% of the club.
  Fact 1.50: Queens Park Rangers' owners' net worths are listed as $345 M and $16.4 B.
  Fact 1.51: Queens Park Rangers' sources of wealth are Air Asia, Tune Group and ArcelorMittal.
  Fact 1.52: Reading's owners are Narin Niruttinanon (50%), Sasima Srivikorn (25%) and Sumrith Thanakarnjanasuth (25%).
  Fact 1.53: Sheffield United's owner Abdullah bin Musa'ed holds 50% of the club.
  Fact 1.54: Sheffield United's owner net worth is $155 M.
  Fact 1.55: Sheffield United's sources of wealth are property and oil.
  Fact 1.56: Sheffield Wednesday's owner is Dejphon Chansiri.
  Fact 1.57: Sheffield Wednesday's source of wealth is Thai Union Group.
  Fact 1.58: Sunderland's owner is Ellis Short.
  Fact 1.59: Sunderland's owner net worth is $2.9 B.
  Fact 1.60: Sunderland's sources of wealth are Lone Star Funds and Skibo Castle.
  Fact 1.61: Wolverhampton Wanderers' owners are Fosun International (parent company) and Guo Guangchang (co-owner of Fosun).
  Fact 1.62: Wolverhampton Wanderers' owner net worth is $6.2 B.
  Fact 1.63: Wolverhampton Wanderers' source of wealth is investment.

Retrieved items:
<item 1>
List of owners of English football clubs
$250 M DW Sports Fitness , JJB Sports League Two ( edit ) Club Owner ( s ) Estimated combined net worth Source of wealth Accrington Stanley The Styring Family (
12 % ) Accrington Stanley Supporters Fund ( 12 % ) Peter Marsden ( 10 % ) Investment trust Barnet Blackpool Owen Oyston ( 80 % ) Valeri Belokon ( 25 % ) 07 !
$105 M $195 M Publishing , Media & Estate Agency Finance , Media , Food Industry & Mining Cambridge United Grosvenor Fund Management Grosvenor Group Owned by
the Duke of Westminster and family Property Carlisle United ( more information ) A. Jenkins ( 37 % of 93 % holding company ) J. Nixon ( 18 % ) S. Pattison ( 18
% ) The United Trust ( 25.4 % ) Pioneer Foods Businessman ( retired ) Carlisle Glass Investment Trust Cheltenham Town Paul Baker Chesterfield Dave Allen
Colchester United Robbie Cowling 09 !
</item 1>

<item 2>
List of owners of English football clubs
Jump up ^ `` Ownership '' . Fleetwood Town F.C . Archived from the original on 6 August 2012 . Retrieved 17 February 2013 . Jump up ^ `` Company details '' .
Milton Keynes Dons F.C . Retrieved 12 February 2013 . Jump up ^ `` Company Structure '' . MK Dons Supporters Association . Archived from the original on 8 April
2013 . Retrieved 12 February 2013 . Jump up ^ `` Club Details '' . Northampton Town F.C . Retrieved 4 July 2013 . Jump up ^ `` Club Officials '' . Oldham
Athletic F.C . Archived from the original on 28 July 2012 . Retrieved 12 February 2013 . Jump up ^ `` Who 's Who '' . Rotherham United F.C. 24 May 2012 .
Retrieved 4 September 2014 . Jump up ^ `` Stewart pumps in £ 30m to promotion hopefuls Rotherham '' . Yorkshire Post .
</item 2>

<item 3>
List of owners of English football clubs
Jump up ^ `` ACCOUNTS & OWNERSHIP '' . West Bromwich Albion F.C. 2 October 2007 . Retrieved 12 February 2015 . Jump up ^
http://www.birminghammail.co.uk/news/business/birmingham-post-rich-list-2017-12432030 . Retrieved 26 January 2017 . Missing or empty title = ( help ) Jump up ^
`` Ownership '' . West Ham United F.C. 23 August 2010 . Archived from the original on 6 September 2009 . Retrieved 11 May 2014 . Jump up ^ `` Who 's Who '' .
Aston Villa F.C . Retrieved 17 August 2016 . Jump up ^ `` Dr Tony Xia '' . Quora . Retrieved 17 August 2016 . Jump up ^
http://almajir.net/useful-information/details-of-ownership/ . Missing or empty title = ( help ) Jump up ^ Chris Wickham . `` Company Details '' . Brentford F.C
. Retrieved 29 May 2014 .
</item 3>

<item 4>
List of owners of English football clubs
^ Jump up to : `` The Football Rich List 2011 / 12 : The Full 100 '' . Four Four Two . Retrieved 13 February 2013 . Jump up ^ `` Board of Directors / CEO '' .
Burnley F.C . Retrieved 9 May 2014 . Jump up ^ `` The Rich List 2014 '' . Hertfordshire Life . 31 March 2014 . Retrieved 12 May 2014 . Jump up ^ `` Club
Personnel '' . Chelsea F.C . Retrieved 9 August 2015 . Jump up ^ `` # 139 Roman Abramovich '' . Forbes . Retrieved 19 May 2017 . Jump up ^ `` # 745 Joshua
Harris '' . Forbes . Retrieved 19 May 2017 . Jump up ^ `` Senior changes at Tag Worldwide '' . Williams Lea. 24 October 2012 . Retrieved 16 February 2013 . Jump
up ^ `` # 896 Farhad Moshiri '' . Forbes . Retrieved 19 May 2017 .
</item 4>

<item 5>
List of owners of English football clubs
Jump up ^ `` Shahid Khan '' . Forbes . Forbes.com LLC. 19 May 2017 . Retrieved 19 May 2017 . Jump up ^ `` Who 's Who At The KC '' . Hull City F.C. 25 June 2012
. Retrieved 9 May 2014 . Jump up ^ `` Sunday Times Rich List 2017 reveals Yorkshire 's 20 wealthiest people '' . Hull Daily Mail . Archived from the original on
2 May 2017 . Retrieved 19 May 2017 . Jump up ^ www.calcioefinanza.it Leeds http://www.calcioefinanza.it/2017/01/04/leeds-cellino-radrizzani/ Leeds Check url =
value ( help ) . Retrieved 2017 - 01 - 10 . Missing or empty title = ( help ) Jump up ^ leeds united
https://www.leedsunited.com/news/club-news/21921/club-statement . Retrieved 2017 - 05 - 23 .
</item 5>

<item 6>
Manchester United F.C.
Stoke City Swansea City Tottenham Hotspur Watford West Bromwich Albion West Ham United Former Aston Villa Barnsley Birmingham City Blackburn Rovers Blackpool
Bolton Wanderers Bradford City Cardiff City Charlton Athletic Coventry City Derby County Fulham Hull City Ipswich Town Leeds United Middlesbrough Norwich City
Nottingham Forest Oldham Athletic Portsmouth Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Swindon Town Wigan Athletic Wimbledon (
defunct ) Wolverhampton Wanderers ( returning in 2018 - 19 ) Competition Teams winners Players foreign foreign scorers winners Managers Stadia Founding
Broadcasting foundation Broadcasters Referees Statistics and awards Records All - time table Hat - tricks Highest scores Golden Boot Golden Glove Manager of the
Season Player of the Season Manager of the Month Player of the Month Goal of the Month Players with 500 + appearances Players with 100 + goals Top scorers by
season Goalkeepers with 100 + clean sheets 10 Seasons Awards 20 Seasons Awards Finances Richest clubs : Deloitte list Forbes ' list Team owners Transfer records
Game 39 Premier League -- Football League gulf Associated competitions Asia Trophy FA Community Shield FA Cup EFL Cup UEFA Champions League UEFA Europa League
Premier League 2 U18 Premier League Premier
</item 6>

<item 7>
List of owners of English football clubs
$260 M Bulkhaul Limited Millwall John Berylson Richard Smith 11 ! $175 M Chestnut Hill Ventures Norwich City ( more information ) Delia Smith and Michael Wynn -
Jones ( 53 % ) Michael Foulger ( 15 % ) 20 ! $30 M Food industry Publishing Poultry Nottingham Forest Evangelos Marinakis 21 ! $650 M Owner of Olympiacos F.C.
Preston North End Trevor Hemmings CVO ( 51.4 % ) 02 ! $720 M Blackpool Tower , horse racing , investment , Northern Trust , Sportech Queens Park Rangers ( more
information ) Tony Fernandes ( 66 % ) Lakshmi Mittal ( 33 % ) 03 ! $345 M $16.4 B Air Asia , Tune Group ArcelorMittal Reading ( more information ) Narin
Niruttinanon ( 50 % ) Sasima Srivikorn ( 25 % ) Sumrith Thanakarnjanasuth ( 25 % ) Sheffield United Abdullah bin Musa'ed ( 50 % ) 03 !
</item 7>

<item 8>
List of owners of English football clubs
$155 M Property Oil Sheffield Wednesday Dejphon Chansiri Thai Union Group Sunderland Ellis Short 09 ! $2.9 B Lone Star Funds , Skibo Castle Wolverhampton
Wanderers Fosun International ( parent company ) Guo Guangchang ( co-owner of Fosun ) $6.2 B Investment League One ( edit ) Club Owner ( s ) Estimated combined
net worth Source of wealth AFC Wimbledon Wimbledon Football Club Supporters ' Society ( The Dons Trust ) Supporters Trust Blackburn Rovers Balaji & Venkatesh
Rao ( 99.9 % ) 04 ! $650 M Venkateshwara Hatcheries Group Bradford City Bristol Rovers Dwane Sports ( 92 % ) Banking and tourism Bury Save Our Shakers Trust (
63.8 % ) The Bury F.C. Supporters Society Ltd ( Forever Bury ) ( 11 % ) Investment trusts Charlton Athletic Roland Duchatelet ( 95 % ) 24 ! Staprix NV Doncaster
Rovers John Ryan Dick Watson ( 26 % ) Terry Bramall CBE 07 !
</item 8>

<item 9>
List of owners of English football clubs
List of owners of English football clubs - wikipedia List of owners of English football clubs Jump to : navigation , search This is a list of the current owners
of English football clubs , as well as ( in some cases ) their estimated net worth and source of wealth . All figures are listed in millions rather than
billions . For example , £ 1,000 m would be one billion ( 1,000,000,000 ) pounds . Only shareholders with a significant interest ( above 10 % ) are listed .
Contents ( hide ) 1 Premier League 2 Football League Championship 3 League One 4 League Two 5 References Premier League ( edit ) This list is incomplete ; you
can help by expanding it . Club Owner ( s ) Estimated combined net worth Source of wealth Arsenal ( more information ) E. Stanley Kroenke ( 67.05 % ) Alisher
Usmanov ( 30.04 % ) 15 !
</item 9>

<item 10>
List of owners of English football clubs
$22.4 B Kroenke Sports Enterprises Metal and mining , investment Bournemouth Maxim Demin ( 75 % ) PEAK6 Investments ( 25 % ) Petrochemicals trading Seven
Developments Brighton & Hove Albion Tony Bloom ( 75.61 % ) 12 ! $1.7 B Online Gambling , Real Estate , Property , Land Development & Investments Burnley Mike
Garlick ( 49.3 % ) John Banaszkiewicz ( 27.55 % ) 18 ! $80 M -- - Michael Bailey Associates Freight Investor Services Chelsea ( more information ) Roman
Abramovich 03 ! $9.3 B Oil and industry Crystal Palace Steve Parish Martin Long Joshua Harris David S. Blitzer Jeremy Hosking Stephen Browett 15 ! $65 M $100 M
$3.2 B $1.3 B $250 M $110 M Tag Worldwide Churchill Insurance Apollo Global Management Blackstone Group Marathon Asset Management Farr Vintners Everton ( more
information ) Farhad Moshiri ( 49.9 % ) Bill Kenwright CBE Jon Woods 15 !
</item 10>

<item 11>
List of owners of English football clubs
A.F.C. Sunderland . Retrieved 9 May 2014 . Jump up ^ `` How the English Premier League Clubs ' Owners Got Rich '' . Archived from the original on 13 January
2015 . Retrieved 11 December 2016 . Jump up ^ `` # 226 Guo Guangchang '' . Forbes . Retrieved 19 May 2017 . Jump up ^ `` Bury FC Ownership '' . Bury F.C. 25
June 2012 . Retrieved 12 February 2013 . Jump up ^ `` Directors '' . Charlton Athletic F.C. 30 July 2013 . Retrieved 12 May 2014 . Jump up ^ `` Who 's Who at
Doncaster Rovers '' . Doncaster Rovers F.C . Retrieved 12 February 2013 . Jump up ^ `` Terry Bramall Awarded CBE '' . Doncaster Rovers F.C. 29 December 2012 .
Retrieved 13 February 2013 . Jump up ^ `` Ownership '' . Fleetwood Town F.C .
</item 11>

<item 12>
List of owners of English football clubs
`` Trevor Hemmings ' Northern Trust returns to profit '' . The Daily Telegraph . London . Retrieved 12 February 2013 . Jump up ^ `` Company details '' . Queens
Park Rangers F.C. 10 July 2012 . Archived from the original on 10 August 2012 . Retrieved 12 February 2012 . Jump up ^ `` # 28 Anthony Fernandes '' . Forbes .
Retrieved 27 May 2014 . Jump up ^ `` # 56 Lakshmi Mittal '' . Forbes . Retrieved 19 May 2017 . Jump up ^ Details , Company . `` COMPANY DETAILS '' . Retrieved
29 July 2016 . Jump up ^ `` Fantasy football nut Saudi Prince Abdullah is joint owner of League One side Sheffield United '' . Daily Mail . London . 3 September
2013 . Retrieved 5 September 2013 . Jump up ^ `` Board & Management '' . A.F.C. Sunderland . Retrieved 9 May 2014 .
</item 12>

<item 13>
List of owners of English football clubs
Brentford F.C . Retrieved 29 May 2014 . Jump up ^ `` # 1098 Stephen Lansdown '' . Forbes . Retrieved 19 May 2017 . Jump up ^ `` Club Ownership '' . Cardiff City
F.C . Retrieved 30 November 2013 . Jump up ^ `` Forbes ' Billionaires '' . Forbes . Jump up ^ `` Club Statement : Mel Morris Completes Purchase Of Derby County
'' . Derby County F.C. 4 September 2015 . Retrieved 4 September 2015 . Jump up ^ `` Sunday Times Rich List : Candy Crush tycoon Mel Morris and Duke of
Devonshire among Derbyshire 's millionaires '' . Derby Telegraph . 26 April 2015 . Archived from the original on 3 May 2015 . Retrieved 26 April 2015 . Jump up
^ `` Welcome To Shahid Khan '' . Fulham FC. 12 July 2013 . Retrieved 12 July 2013 . Jump up ^ `` Shahid Khan '' . Forbes .
</item 13>

<item 14>
List of owners of English football clubs
$2.3 B Steel and energy Theatre production Planet Hollywood Ocean Software Huddersfield Town Dean Hoyle 09 ! $475 M Card Factory Leicester City The
Srivaddhanaprabha Family 10 ! $4.9 B King Power International Group Liverpool ( more information ) John W. Henry 11 ! $2.5 B Fenway Sports Group Manchester City
( more information ) Mansour bin Zayed Al Nahyan ( 87 % ) China Media Capital ( 13 % ) 01 ! $44 B Oil and industry investment Government Manchester United (
more information ) The Glazer Family 06 ! $4.9 B First Allied Corporation , Tampa Bay Buccaneers Newcastle United ( more information ) Mike Ashley 04 ! $3.3 B
Sports Direct International Southampton Gao Jisheng ( 80 % ) Katharina Liebherr ( 20 % ) 07 ! $3.9 B + Lander Sports Development Co Ltd Inheritance Stoke City
The Coates Family 08 !
</item 14>

<item 15>
List of owners of English football clubs
$3.1 B Bet365 Swansea City Stephen Kaplan & Jason Levien ( 68 % ) Swansea City Supporters Trust ( 21.1 % ) -- - -- - Memphis Grizzlies and D.C. United
Investment trust Tottenham Hotspur ( more information ) Joe Lewis ( 70.6 % of 85 % holding company ) Daniel Levy ( 29.4 % of 85 % holding company ) 05 ! $5.6 B
-- - Tavistock Group ENIC Group Watford Gino Pozzo -- - Businessman West Bromwich Albion ( more information ) Guochuan Lai ( 87.8 % ) 18 ! $6.2 B Investment
West Ham United ( more information ) David Sullivan ( 51.1 % ) David Gold ( 35.1 % ) Straumur Investment Bank ( 10 % ) 13 ! $520 M $325 M -- - Daily Sport ,
Sunday Sport Gold Group International Straumur Investment Bank Football League Championship ( edit ) Club Owner ( s ) Estimated combined net worth ( £ m )
Source of wealth Aston Villa ( more information ) Dr. Tony Xia $1.2 B !
</item 15>

<item 16>
List of owners of English football clubs
`` 9 . Katharina Liebherr -- Southampton -- Net Worth : $3 Billion '' . The Richest . Retrieved 19 May 2014 . Jump up ^ `` Who 's Who at Stoke City Football
Club '' . Stoke City F.C . Retrieved 12 May 2014 . Jump up ^ `` Online gambling makes Stoke woman a billionaire '' . Financial Times . 13 April 2015 . Retrieved
17 January 2016 . Jump up ^ `` Club Ownership '' . Swansea City F.C. 11 August 2016 . Retrieved 12 September 2016 . Jump up ^ `` SHAREHOLDER FAQS '' . Tottenham
Hotspur F.C . Retrieved 9 May 2014 . Jump up ^ `` # 269 Joe Lewis '' . Forbes . Retrieved 19 May 2017 . Jump up ^ `` Club Contacts '' . Watford -- ~ ~ ~ ~ F.C.
12 November 2012 . Retrieved 12 February 2013 . Jump up ^ `` ACCOUNTS & OWNERSHIP '' .
</item 16>

<item 17>
Reading F.C.
Brentford Bristol City Burton Albion Cardiff City Derby County Fulham Hull City Ipswich Town Leeds United Middlesbrough Millwall Norwich City Nottingham Forest
Preston North End Queens Park Rangers Reading Sheffield United Sheffield Wednesday Sunderland Wolverhampton Wanderers Former clubs AFC Bournemouth Blackburn
Rovers Blackpool Brighton & Hove Albion Burnley Charlton Athletic Colchester United Coventry City Crewe Alexandra Crystal Palace Doncaster Rovers Gillingham
Huddersfield Town Leicester City Luton Town Milton Keynes Dons Newcastle United Oldham Athletic Peterborough United Plymouth Argyle Portsmouth Rotherham United
Scunthorpe United Southampton Southend United Stoke City Swansea City Swindon Town Watford West Bromwich Albion West Ham United Wigan Athletic Yeovil Town
Competition Seasons Teams ( winners ) Players ( foreign ) ( International Caps ) Managers ( current ) Stadia Referees Statistics and awards Record EFL Awards
Golden Boot Golden Glove Manager of the Month Player of the Month Hat - tricks Young Player of the Month Finances Club Owners Premier League -- Football League
gulf Sponsors Coca - Cola ( 2004 -- 10 ) Npower ( 2010 -- 13 ) Sky Bet ( 2013 -- 18 ) Associated competitions
</item 17>

<item 18>
List of owners of English football clubs
Tony Xia $1.2 B ! $1.2 B Recon Group Barnsley Patrick Cryne 14 ! $40 M iSOFT Birmingham City ( more information ) Paul Suen ( 60.78 % ) Wang Lei ( 5.28 % )
Carson Yeung ( 6.51 % ) 21 ! $570 M Birmingham International Holdings Bolton Wanderers Eddie Davies CBE 13 ! $52 M Strix Brentford Matthew Benham ( 96 % )
Bristol City Stephen Lansdown 01 ! $1.9 B Hargreaves Lansdown Burton Albion Ben Robinson Cardiff City Vincent Tan ( 51 % ) 01 ! $820 M Berjaya Group Derby
County Mel Morris $520 M King Fulham ( more information ) Shahid Khan 09 ! $8.9 B Flex - N-Gate Corp ( automobile parts manufacturer ) Hull City The Allam
Family 15 ! $325 M Allam Marine Ipswich Town Marcus Evans 02 ! $825 M Marcus Evans Group Leeds United Andrea Radrizzani Eleonora Sports Ltd Aser Group Company
Middlesbrough Steve Gibson 10 !
</item 18>

<item 19>
List of owners of English football clubs
$36 M MYA Cosmetic Surgery Construction Keepmoat Fleetwood Town Andy Pilley ( 98 % ) BES Group Gillingham Paul Scally Milton Keynes Dons Pete Winkelman InterMK
Group Northampton Town David Anthony Cardoza Anthony Michael Cardoza Deborah Jones Trustees of Stuart Wilson Oldham Athletic Simon Corney ( 97 % ) Oxford United
Ian Lenagan Peterborough United Darragh MacAnthony Property Investment Rochdale Chris Dunphy Plymouth Argyle James Brent Portsmouth Michael Eisner $1 B Media ;
former CEO of The Walt Disney Company ; Tornante Rotherham United Tony Stewart 49 % J Stewart 46 % R Stewart 5 % $180 M Lighting industry Scunthorpe United
Peter Swann and family $445 M Retail ; live entertainments ; horse racing Shrewsbury Town Roland Wycherley Southend United Ron Martin Property Walsall Jeff
Bonser Wigan Athletic Dave Whelan 17 !
</item 19>

<item 20>
List of owners of English football clubs
$26 M JobServe Coventry City Joy Seppala & Dermot Coleman Sisu Capital Crawley Town The Executors of Bruce Winfield 's Estate Freight transport and inheritance
from marketing services Crewe Alexandra N. Hassall ( 32 % of 60 % holding company ) D. Potts ( 23 % of 60 % holding company ) RJ Rowlinson ( 25 % ) The
Rowlinson Group Exeter City Exeter City FC Supporters ' Trust - Trust Ownership Working Group Supporters Trust Grimsby Town John Fenty ( 42.91 % ) Mike Parker (
22 % ) The Mariners Trust ( 14.13 % ) $18 M Five Star Fish Entrepreneur Supporters Trust Luton Town Luton Town Football Club 2020 LTD Mansfield Town John
Radford Morecambe Peter McGuigan Newport County Newport County AFC Supporters Trust Supporters Trust Notts County Alan Hardy ( 1 ) Paragon ) , private companies
Port Vale Norman Smurthwaite ( 100 % ) $39 M Property Stevenage Phil Wallace ( 91 % ) 05 !
</item 20>
=== END ITEM id=9b6fb9a81bcb7c80 ===

=== ITEM id=98410f24314224df ===
Gold sentences and facts:
Sentence 0: `` Fore ! '' , originally an Australian interjection , is used to warn anyone standing or moving in the flight of a golf ball . The mention of the term in an 1881 Australian Golf Museum indicates that the term was in use at least as early as that period .
  Fact 0.0: Fore is originally an Australian interjection.
  Fact 0.1: Fore is used to warn anyone standing or moving in the flight of a golf ball.
  Fact 0.2: An 1881 Australian Golf Museum mention of the term exists.
  Fact 0.3: The 1881 mention indicates that the term Fore was in use at least as early as 1881.

Retrieved items:
<item 1>
“Fore!” is a golf warning shouted to alert people in or near the path of a wayward ball, which can injure others despite weighing no more than 45.93 g (1.62
oz). The term, originally an Australian interjection, is documented in 1881. Its origin is uncertain: it may derive from the military warning “beware before,”
or from “fore-caddie,” who waits downrange to locate a ball.
</item 1>

<item 2>
Tolkien’s Middle-earth Orcs draw their name from Old English *orcneas* and possibly Latin *Orcus*; Tolkien glossed “orc” as “demon” or “evil spirit.” Orcs,
Goblins, and Uruks are related terms or types. They spoke diverse dialects, often using Westron; Sauron’s forces also used Black Speech, including words such as
*ghâsh* (“fire”) and *snaga* (“slave”). Tolkien
</item 2>

<item 3>
Stone Age
Consequently , the method is often called `` core - and - flake '' . More recently , the tradition has been called `` small flake '' since the flakes were small
compared to subsequent Acheulean tools . `` The essence of the Oldowan is the making and often immediate use of small flakes . '' Another naming scheme is ``
Pebble Core Technology ( PBC ) '' : `` Pebble cores are ... artifacts that have been shaped by varying amounts of hard - hammer percussion . '' Various
refinements in the shape have been called choppers , discoids , polyhedrons , subspheroid , etc . To date no reasons for the variants have been ascertained : ``
From a functional standpoint , pebble cores seem designed for no specific purpose . '' However , they would not have been manufactured for no purpose : ``
Pebble cores can be useful in many cutting , scraping or chopping tasks , but ... they are not particularly more efficient in such tasks than a sharp - edged
rock ... '' The whole point of their utility is that each is a `` sharp - edged rock '' in locations where nature has not provided any .
</item 3>

<item 4>
Orc (Middle-earth)
Christopher Tolkien notes that while the author clearly differentiates between `` goblins and Orcs '' in the Tale of Tinúviel , the two terms appear to be
synonymous in the Tale of Turambar . The word Gongs is also used on a few occasions ; it appears both distinct from Orcs and as a sub-type of Orc . Christopher
Tolkien remarks that Gongs are `` evil beings obscurely related to Orcs '' . Both goblins and Orcs are occasionally mentioned as being `` of Melkor '' and also
acting independently . Orcs , goblins , and gongs appear in Tolkien 's two lexicons of elvish languages . The Qenya Lexicon from approximately 1915 defines Orc
as meaning `` monster , demon '' , and the Gnomish Lexicon dated 1917 defines Orc as `` goblin '' and Gong as `` one of a tribe of the Orcs , a goblin '' .
Christopher Tolkien also notes that in the latter lexicon , the word Gnome ( later Noldor ) is an emendation from Goblin .
</item 4>

<item 5>
Forensic firearm examination
1 Magnetic particle inspection 2.2. 2 Chemical restoration 3 Examination of cartridges 4 Examination of bullets 4.1 Class characteristics 4.2 Individual
characteristics 5 Striation databasing 6 Criticisms 7 See also 8 References History ( edit ) The ability to compare ammunition is a direct result of the
invention of rifling around the turn of the 16th century . By forcing the bullet to spin as it travels down the barrel of the weapon the bullet 's accuracy
greatly increases . At the same time , the rifling leaves marks on the bullet that are indicative of that particular barrel . Prior to mass production of
firearms , each barrel and bullet mold was hand made by gunsmiths making them unique . The first successful documented case of forensic firearm examination
occurred in 1835 when a member of the Bow Street Runners in London matched a recovered bullet from a murder victim to a specific mold in a suspect 's home
confirming that he made the bullet . Further evidence that the bullet maker was the perpetrator was found in his home and he was convicted .
</item 5>

<item 6>
Melbourne Cup
As a former member of the Victoria Turf Club he conceptually founded the great race with the club committed to offering modest prize - money and a hand beaten
gold watch . The conditions for the race would state `` a sweepstakes of 20 sovereigns '' ( starters ) `` , 10 sovereigns forfeit '' ( acceptance ) `` or 5
sovereigns if declared '' ( nominated ) `` , with 200 sovereigns added money ''. Flemington Racetrack Archived 21 September 2011 at the Wayback Machine . Jump
up ^ `` Archer at Thoroughbred Heritage.com '' . Tbheritage.com . Retrieved 2014 - 02 - 01 . ^ Jump up to : Shoalhaven Hall of Sporting Fame Archived 28 March
2011 at the Wayback Machine . ^ Jump up to : Binney , Keith Robert ( 2005 ) . Horsemen of the First Frontier ( 1788 -- 1900 ) and the Serpent 's Legacy .
Volcanic Productions . p. 367 . ISBN 0 - 646 - 44865 - X .
</item 6>

<item 7>
“God Save the King” predates the anthem as a phrase, appearing in the King James Bible and coronation traditions dating to King Edgar in 973. By 1545 it was
reportedly a Royal Navy watchword, answered with “Long to reign over us.” A Gunpowder Plot church prayer may have inspired the anthem’s second verse. In 1745,
*The Gentleman’s Magazine* published a two-voice setting, noting it was sung at London’s Theatre Royals.
</item 7>

<item 8>
Forensic firearm examination
Forensic firearm examination - wikipedia Forensic firearm examination Jump to : navigation , search Part of a series on Forensic science Physiological ( show )
Anthropology Biology Bloodstain pattern analysis Botany Dentistry DNA phenotyping DNA profiling Entomology Epidemiology Medicine Palynology Pathology Podiatry
Toxicology Social ( show ) Psychiatry Psychology Psychotherapy Social work Criminalistics ( hide ) Accounting Body identification Chemistry Facial
reconstruction Fingerprint analysis Firearm examination Footwear evidence Forensic arts Profiling Gloveprint analysis Palmprint analysis Questioned document
examination Vein matching Digital forensics ( show ) Computer exams Data analysis Database study Mobile devices Network analysis Photography Video analysis
Audio analysis Related disciplines ( show ) Electrical engineering Engineering Fire investigation Fire accelerant detection Fractography Linguistics Materials
engineering Polymer engineering Statistics Traffic collision reconstruction Related articles ( show ) Crime scene CSI effect Perry Mason syndrome Pollen
calendar Skid mark Trace evidence Use of DNA in forensic entomology Outline Forensic firearm examination is the forensic process of examining the
characteristics of firearms as well as any cartridges or bullets left behind at a crime scene . Specialists in this field are tasked with linking bullets and
cartridges to weapons and weapons to individuals .
</item 8>

<item 9>
Fore (golf)
These caddies were often warned about oncoming golf balls by a shout of the term `` fore - caddie '' which was eventually shortened to just `` fore ! '' . The
Colonel Bogey March is based on the descending minor third which the original Colonel Bogey whistled instead of yelling Fore around 1914 . Notes ( edit ) Jump
up ^ SND : Fore ^ Jump up to : Why Do Golfers Yell `` Fore '' for Errant Shots ? retrieved June 15 , 2007 Jump up ^ Derivation 4 Fore ! and Caddie retrieved
June 15 , 2007 Jump up ^ The Windsor Magazine : An Illustrated Monthly for Men and Women Vol. 33 , no . 192 ( December 1910 ) References ( edit ) Scott , James
Sibbald David , The British Army : Its Origin , Progress , and Equipment , 1868 Windsor Magazine : An Illustrated Monthly for Men and Women Vol. 32 , no . 292 (
December 1910 ) This golf - related article is a stub . You can help Wikipedia by expanding it .
</item 9>

<item 10>
Fore (golf)
You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Fore_(golf)&oldid=802796028 '' Categories : Golf
terminology Scottish English Golf stubs Hidden categories : All articles with specifically marked weasel - worded phrases Articles with specifically marked
weasel - worded phrases from January 2016 All stub articles Talk About Wikipedia Hrvatski Italiano Norsk Srpskohrvatski / српскохрватски Svenska Edit links This
page was last edited on 28 September 2017 , at 14 : 56 . About Wikipedia
</item 10>

<item 11>
Orc (Middle-earth)
About the goblins of The Hobbit , Tolkien wrote : They are not based on direct experience of mine ; but owe , I suppose , a good deal to the goblin tradition
... especially as it appears in George MacDonald , except for the soft feet which I never believed in . Middle - earth terms for Orcs ( edit ) In the High -
elven tongue Quenya , the word for `` Orc '' was urco , plural urqui , meaning `` bogey '' , or `` bogeyman '' , that is , something that provokes fear . In the
Grey - elven tongue Sindarin , it was orch , plural yrch . In the Dwarven tongue Khuzdul , it was rukhs , plural rakhâs . In the language of the Drúedain or
Wild Men , it was gorgûn . In the Black Speech of Mordor , the equivalent was Uruk , as can be seen in Uruk - hai , `` Orc - folk '' . Orc itself is from
Rohirric and the Hobbit - language , which shared linguistic roots , but the term is clearly related to the older Elvish words .
</item 11>

<item 12>
Golfers’ warning “fore!” may derive from “fore-caddie,” shouted to alert caddies to incoming balls. Around 1914, the original Colonel Bogey reportedly whistled
a descending minor third instead of yelling the warning; this melody inspired the Colonel Bogey March. The source article is a stub.
</item 12>

<item 13>
Fore (golf)
Fore ( golf ) - Wikipedia Fore ( golf ) Jump to : navigation , search The tough rubber core of a golf ball makes it a hazard to others following a wayward shot
, despite its weight not exceeding 45.93 g ( 1.62 oz ) `` Fore ! '' , originally an Australian interjection , is used to warn anyone standing or moving in the
flight of a golf ball . The mention of the term in an 1881 Australian Golf Museum indicates that the term was in use at least as early as that period . It is
believed to come from the military `` beware before '' , which an artilleryman about to fire would yell alerting nearby infantrymen to drop to the ground to
avoid the shells overhead . ( Before may mean `` in front of ( the gun being fired ) '' ; fore may mean `` ( look ) ahead '' . ) Other possible origins include
the term being derived from the term `` fore - caddie '' , a caddie waiting down range from the golfer to find where the ball lands .
</item 13>

<item 14>
Forensic firearm examination analyzes firearms, bullets and cartridges recovered from crime scenes to link ammunition to a weapon and potentially a weapon to an
individual. Rifling, introduced around the 16th century, spins bullets for accuracy and leaves distinctive marks from the barrel. The first documented
successful case occurred in London in 1835: a Bow Street Runner matched a murder victim’s bullet to a mold in a suspect’s home. Further evidence led to the
suspect’s conviction.
</item 14>

<item 15>
Pencil
Consequently , it was called plumbago ( Latin for `` lead ore '' ) . Because the pencil core is still referred to as `` lead '' , or a `` lead '' , many people
have the misconception that the graphite in the pencil is lead , and the black core of pencils is still referred to as lead , even though it never contained the
element lead . The words for pencil in German ( bleistift ) , Irish ( peann luaidhe ) , Arabic ( قلم رصاص qalam raṣāṣ ) , and some other languages literally
mean lead pen . The value of graphite would soon be realised to be enormous , mainly because it could be used to line the moulds for cannonballs ; the mines
were taken over by the Crown and were guarded . When sufficient stores of graphite had been accumulated , the mines were flooded to prevent theft until more was
required . The usefulness of graphite for pencils was discovered as well , but graphite for pencils had to be smuggled . The news of the usefulness of these
early pencils spread far and wide , attracting the attention of artists all over the known world . Because graphite is soft , it requires some form of
encasement .
</item 15>

<item 16>
Orc (Middle-earth)
The original edition of The Hobbit and early drafts of The Lord of the Rings first used goblin everywhere and used hobgoblin for larger , more evil goblins .
While investigating possible sources for the word `` Hobbit '' , Tolkien realised he had made a mistake in using hob - , which is traditionally used to mean a
smaller entity , not a larger one . In later writings , after The Lord of the Rings , ( including The Adventures of Tom Bombadil and many essays published in
The Peoples of Middle - earth ) , Tolkien preferred the spelling Ork , evidently mainly to avoid the form Orcish , which would be naturally pronounced with the
c as / s / instead of / k / in English . Tolkien indeed used the adjective Orkish . According to George MacDonald Fraser in The Light 's on at Signpost ,
Tolkien answered a letter on this subject , confirming that Orcs and goblins were indeed identical . Physical appearance ( edit ) Orcs are described as ugly and
filthy fanged humanoids .
</item 16>

<item 17>
List of narrative techniques
Flashback ( or analeptic reference ) General term for altering time sequences , taking characters back to the beginning of the tale , for instance The story of
`` The Three Apples '' in Arabian Nights tale begins with the discovery of a young woman 's dead body . After the murderer later reveals himself , he narrates
his reasons for the murder as a flashback of events leading up to the discovery of her dead body at the beginning of the story . Flashforward Also called
prolepsis , a scene that temporarily jumps the narrative forward in time . Flashforwards often represent events expected , projected , or imagined to occur in
the future . They may also reveal significant parts of the story that have not yet occurred , but soon will in greater detail . Occurs in A Christmas Carol when
Mr. Scrooge visits the ghost of the future . It is also frequent in the later seasons of the television series Lost . Foreshadowing Implicit yet intentional
efforts of an author to suggest events which have yet to take place in the process of narration .
</item 17>

<item 18>
The excerpts trace several songs and works: golf’s “fore” may come from “fore-caddie,” while Colonel Bogey’s whistle inspired a march; “Wade in the Water” is a
1901-published spiritual with disputed Underground Railroad meanings; and hymns by Spafford and Scriven express faith and comfort. They also note Mozart’s
Symphony No. 40 and Barrett Browning’s love sonnets. Most material concerns “God Save the King/Queen”: its uncertain
</item 18>

<item 19>
Forensic examiners use a bullet’s class characteristics to rule out incompatible firearms and sometimes infer a make or model. These include lands and grooves
(the barrel’s raised and recessed rifling), caliber (barrel diameter), and rifling twist direction, which leaves striations on the bullet. Most barrels have
right-handed twists; Colt firearms are noted for left-handed twists.
</item 19>

<item 20>
The Wikipedia page “Fore (golf)” is categorized under golf terminology, Scottish English, and golf stubs. It was last edited on September 28, 2017, and includes
links to several other language versions.
</item 20>
=== END ITEM id=98410f24314224df ===
