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

This file has 2 items.

=== ITEM id=aab121301dfd94c6 ===
Gold sentences and facts:
Sentence 0: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution. The independent nation collected taxes on imports (``tariffs ''), whiskey, and (for a while) on glass windows. States and localities collected poll taxes on voters and property taxes on land and commercial buildings. There are state and federal excise taxes. State and federal inheritance taxes began after 1900, while the states (but not the federal government) began collecting sales taxes in the 1930s. The United States imposed income taxes briefly during the Civil War and the 1890s. In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.
  Fact 0.0: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s.
  Fact 0.1: The colonial protest against British taxation policy led to the American Revolution.
  Fact 0.2: The independent nation collected taxes on imports ('tariffs').
  Fact 0.3: The independent nation collected taxes on whiskey.
  Fact 0.4: The independent nation collected taxes on glass windows for a while.
  Fact 0.5: States and localities collected poll taxes on voters.
  Fact 0.6: States and localities collected property taxes on land and commercial buildings.
  Fact 0.7: There are state and federal excise taxes.
  Fact 0.8: State and federal inheritance taxes began after 1900.
  Fact 0.9: The states, but not the federal government, began collecting sales taxes in the 1930s.
  Fact 0.10: The United States imposed income taxes briefly during the Civil War.
  Fact 0.11: The United States imposed income taxes briefly during the 1890s.
  Fact 0.12: In 1913, the 16th Amendment was ratified.
  Fact 0.13: The 16th Amendment permanently legalized an income tax.
Sentence 1: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 1.0: In 1864, as feared by Jeremy F. Gilmer, Atlanta became the target of a major Union invasion.
  Fact 1.1: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 1.2: The battles in metropolitan Atlanta included the Battle of Peachtree Creek.
  Fact 1.3: The battles in metropolitan Atlanta included the Battle of Atlanta.
  Fact 1.4: The battles in metropolitan Atlanta included the Battle of Ezra Church.
  Fact 1.5: The battles in metropolitan Atlanta included the Battle of Jonesboro.
  Fact 1.6: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 1.7: Hood evacuated Atlanta after a five-week siege mounted by Union Gen. William Sherman.
  Fact 1.8: Hood ordered all public buildings and possible Confederate assets destroyed.
Sentence 2: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 2.0: 'Dunn Dunn' was produced by Born Immaculate and DJ Pooh.
  Fact 2.1: 'Dunn Dunn' is the second single from Shawty Lo's debut solo album, 'Units in the City'.
  Fact 2.2: Part of Shawty Lo's third single, 'Foolish,' is played at the end of 'Dunn Dunn'.
  Fact 2.3: At the end of the 'Dunn Dunn' video, 'to be continued' is seen on the screen.
Sentence 3: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 3.0: The discography of Shawty Lo covers an American hip hop recording artist from Atlanta, Georgia.
  Fact 3.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 3.2: The discography of Shawty Lo consists of one studio album.
  Fact 3.3: The discography of Shawty Lo consists of one posthumous album.
  Fact 3.4: The discography of Shawty Lo consists of 15 mixtapes.
  Fact 3.5: The discography of Shawty Lo consists of 20 singles, including 12 as a featured artist.

Retrieved items:
<item 1>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 1>

<item 2>
The Needle and the Damage Done
``The Needle and the Damage Done ''is a song by Neil Young that describes the destruction caused by the heroin addiction of musicians he knew. Though not
specifically about him, the song was inspired by the heroin addiction of his friend and Crazy Horse bandmate Danny Whitten. It previews the theme of the
Tonight's the Night album that reflects Young's grief over the heroin overdose and death of both Whitten and Bruce Berry, a roadie for Young and Crazy Horse.
</item 2>

<item 3>
James Hemming
James Hemming died in Kingston Hospital, Kingston upon Thames, leaving an estate worth £1,615,879 net. Beneficiaries from his will included Oxfam, National
Children's Bureau, Amnesty International UK, Friends of the Earth, World Wide Fund for Nature, Greenpeace, Cancer Research Campaign, British Humanist
Association, Arthritis and Rheumatism Council, Unicef, and the Adlerian Society for Individual Psychology.
</item 3>

<item 4>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 4>

<item 5>
Modern display of the Confederate battle flag
The Confederate battle flag was raised over the State House on April 11, 1961 at the request of Representative John May, ostensibly as a part of opening
celebrations of the Confederate War Centennial, according to Dr. Daniel Hollis, an appointed member of the centennial commission. Many historians point out that
the appearance of the flag likely had a more nefarious purpose: to symbolize Southern defiance in the face of a burgeoning Civil Rights Movement. In March 1962,
lawmakers passed a resolution directing the flag be flown over the State House. As Time magazine later noted, the move was ``a states' - rights rebuff to
desegregation. ''
</item 5>

<item 6>
Lewis A. Grant
Lewis Addison Grant (January 17, 1828 – March 20, 1918) was a teacher, lawyer, soldier in the Union Army during the American Civil War, and later United States
Assistant Secretary of War. He was among the leading officers from the state of Vermont, and received the Medal of Honor for "personal gallantry and
intrepidity."
</item 6>

<item 7>
Thomas Mitchell (actor)
Thomas John Mitchell (July 11, 1892 -- December 17, 1962) was an American actor. Among his most famous roles in a long career are those of Gerald O'Hara in Gone
with the Wind, Doc Boone in Stagecoach, Uncle Billy in It's a Wonderful Life and Mayor Jonas Henderson in High Noon. Mitchell was the first male actor to win an
Oscar, an Emmy, and a Tony Award.
</item 7>

<item 8>
Cedar Creek (Dix River tributary)
Cedar Creek, located in Lincoln County in south-central Kentucky, USA, is an tributary to the Dix River. Via the Dix, Kentucky and Ohio rivers, it is part of
the Mississippi River watershed. In 2002, a section of Cedar Creek was impounded to form Cedar Creek Lake.
</item 8>

<item 9>
Tax ladder
Tax ladder is a term sometimes used to refer to the formula for calculating a taxpayer's tax liability in a given year for United States federal personal income
tax purposes. The term "ladder" is used because as your taxable income increases, you "climb" the ladder and your tax rate increases.
</item 9>

<item 10>
Capital punishment in Ireland
Capital punishment in the Republic of Ireland was abolished in statute law in 1990, having been abolished in 1964 for most offences including ordinary murder.
The last to be executed was Michael Manning, hanged for murder in 1954. All subsequent death sentences, the last handed down in 1985, were commuted by the
President, on the advice of the Government, to terms of imprisonment of up to 40 years. The Twenty - first Amendment of the constitution, passed by referendum
in 2001, prohibits the reintroduction of the death penalty, even during a state of emergency or war. Capital punishment is also forbidden by several human
rights treaties to which the state is a party.
</item 10>

<item 11>
Wars of the Three Kingdoms
The Wars of the Three Kingdoms, sometimes known as the British Civil Wars, formed an intertwined series of conflicts that took place in the kingdoms of England,
Ireland, and Scotland between 1639 and 1651. The English Civil War proper has become the best-known of these conflicts; it included the abolition of the
monarchy and the execution of the kingdoms' monarch, Charles I, by the English Parliament in 1649.
</item 11>

<item 12>
Ellen Dickson
Ellen Dickson (18194 July 1878) was an English composer who also used the pseudonym Dolores Dickson. She was born in Woolwich, England and died in Lyndhurst,
England.
</item 12>

<item 13>
Thomas Clarke Rye
Thomas Clarke Rye (June 2, 1863September 12, 1953) was an American politician who served as Governor of Tennessee from 1915 to 1919. An ardent supporter of
prohibition of alcoholic beverages, he helped reunify the state's Democratic Party, which had been divided over the
</item 13>

<item 14>
Larry Richardson
Larry Richardson (August 9, 1927- June 17, 2007) was an American bluegrass and old time banjoist and guitarist from Galax, Virginia. He is known for his work
with the Lonesome Pine Fiddlers, Bill Monroe and His Bluegrass Boys, and the Blue Ridge Boys.
</item 14>

<item 15>
Thomas Plunkett
Thomas Plunkett (1841 - March 10, 1885) was a color bearer during the American Civil War. He carried the banner of the 21st Regiment Massachusetts Volunteer
Infantry at the Battle of Fredericksburg when a cannon blast took away both of his arms and wounded him in the chest. He pressed the flag against his chest with
what remained of his arms and continued until one of the color guard took the flag from him so he could retire. Both of his arms were eventually amputated, and
it would take another two years for him to recover. For his actions during the battle Plunkett received the Medal of Honor. Battery Plunkett, a battery of two
4-inch rapid firing guns at Fort Warren on Georges Island in Boston Harbor (MA), was completed in 1899 and named in his honor.
</item 15>

<item 16>
Dunn Spur
Dunn Spur () is a prominent rock spur which descends from Mount Blackburn and extends for along the north side of Van Reeth Glacier, in the Queen Maud Mountains
of Antarctica. It was mapped by the United States Geological Survey from surveys and from U.S. Navy air photos, 1960–63, and was named by the Advisory Committee
on Antarctic Names for Thomas H. Dunn of U.S. Navy Squadron VX-6, an aircrewman on photographic aircraft over Antarctica on Operation Deep Freeze 1964, 1966 and
1967.
</item 16>

<item 17>
Battle of Bunker Hill
The battle was a tactical victory for the British, but it proved to be a sobering experience for them, involving many more casualties than the Americans had
incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular army troops in battle.
Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties were comparatively much
fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 17>

<item 18>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 18>

<item 19>
Amsterdam
In the 16th century, the Dutch rebelled against Philip II of Spain and his successors. The main reasons for the uprising were the imposition of new taxes, the
tenth penny, and the religious persecution of Protestants by the newly introduced Inquisition. The revolt escalated into the Eighty Years' War, which ultimately
led to Dutch independence. Strongly pushed by Dutch Revolt leader William the Silent, the Dutch Republic became known for its relative religious tolerance. Jews
from the Iberian Peninsula, Huguenots from France, prosperous merchants and printers from Flanders, and economic and religious refugees from the
Spanish-controlled parts of the Low Countries found safety in Amsterdam. The influx of Flemish printers and the city's intellectual tolerance made Amsterdam a
centre for the European free press.
</item 19>

<item 20>
Bartholomew Dillon
Sir Bartholomew Dillon (died 1533) was a leading Irish judge of the sixteenth century who held the offices of Chief Baron of the Irish Exchequer and Chief
Justice of the King's Bench in Ireland.
</item 20>

<item 21>
That Ain't No Way to Go
``That Ai n't No Way To Go ''Single by Brooks & Dunn from the album Hard Workin 'Man B - side`` I Ca n't Put Out This Fire'' Released March 28, 1994 Format CD
Single, 7 ''Recorded 1992 -- 1993 Genre Country Length 3: 37 Label Arista 12669 Songwriter (s) Kix Brooks Don Cook Ronnie Dunn Producer (s) Don Cook Scott
Hendricks Brooks & Dunn singles chronology ``Rock My World (Little Country Girl)'' (1993)`` That Ai n't No Way To Go ''(1994) ``She's Not the Cheatin' Kind''
(1994)`` Rock My World (Little Country Girl) ''(1993) ``That Ai n't No Way To Go'' (1994)`` She's Not the Cheatin 'Kind ''(1994)
</item 21>

<item 22>
Duffield, Virginia
Duffield is a town in Scott County, Virginia, United States. The population was 91 at the 2010 census. It is part of the Kingsport–Bristol (TN)–Bristol (VA)
Metropolitan Statistical Area, which is a component of the Johnson City–Kingsport–Bristol, TN-VA Combined Statistical Area – commonly known as the "Tri-Cities"
region.
</item 22>

<item 23>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 23>

<item 24>
History of taxation in the United States
Congress enacted an income tax in October 1913 as part of the Revenue Act of 1913, levying a 1% tax on net personal incomes above $3,000, with a 6% surtax on
incomes above $500,000. By 1918, the top rate of the income tax was increased to 77% (on income over $1,000,000, equivalent of 15,300,000 in 2012 dollars) to
finance World War I. The average rate for the rich however, was only 15%. The top marginal tax rate was reduced to 58% in 1922, to 25% in 1925 and finally to
24% in 1929. In 1932 the top marginal tax rate was increased to 63% during the Great Depression and steadily increased, reaching 94% (on all income over
$200,000, equivalent of 2,500,000 in 2012 dollars) in 1945. During World War II, Congress introduced payroll withholding and quarterly tax payments.
</item 24>

<item 25>
Found Drowned
Found Drowned is an oil painting by George Frederic Watts, c. 1850, inspired by Thomas Hood's 1844 poem "The Bridge of Sighs".
</item 25>

<item 26>
Independence Day (United States)
Coincidentally, both John Adams and Thomas Jefferson, the only signers of the Declaration of Independence later to serve as Presidents of the United States,
died on the same day: July 4, 1826, which was the 50th anniversary of the Declaration. Although not a signer of the Declaration of Independence, James Monroe,
another Founding Father who was elected as President, also died on July 4, 1831. He was the third President in a row who died on the anniversary of
independence. Calvin Coolidge, the 30th President, was born on July 4, 1872; so far he is the only U.S. President to have been born on Independence Day.
</item 26>

<item 27>
Police
With the initial investment of £4,200, the new trial force of the Thames River Police began with about 50 men charged with policing 33,000 workers in the river
trades, of whom Colquhoun claimed 11,000 were known criminals and "on the game." The force was a success after its first year, and his men had "established
their worth by saving £122,000 worth of cargo and by the rescuing of several lives." Word of this success spread quickly, and the government passed the Marine
Police Bill on 28 July 1800, transforming it from a private to public police agency; now the oldest police force in the world. Colquhoun published a book on the
experiment, The Commerce and Policing of the River Thames. It found receptive audiences far outside London, and inspired similar forces in other cities,
notably, New York City, Dublin, and Sydney.
</item 27>

<item 28>
William Stephen Raikes Hodson
William Stephen Raikes Hodson (19 March 1821 – 11 March 1858) was a British leader of irregular light cavalry during the Indian Rebellion of 1857, commonly
referred to as the Indian Mutiny or the Sepoy Mutiny. He was known as "Hodson of Hodson's Horse".
</item 28>

<item 29>
Dow City, Iowa
As of the census of 2010, there were 510 people, 219 households, and 137 families residing in the city. The population density was 1,593.8 inhabitants per
square mile (615.4/km2). There were 242 housing units at an average density of 756.3 per square mile (292.0/km2). The racial makeup of the city was 93.1% White,
0.2% Native American, 6.1% from other races, and 0.6% from two or more races. Hispanic or Latino of any race were 9.0% of the population.
</item 29>

<item 30>
Menomonie (town), Wisconsin
Menomonie is a town in Dunn County, Wisconsin, United States. The population was 3,174 at the 2000 census. The unincorporated communities of Cedar Falls and
Irvington lie within the town, as does most of the City of Menomonie.
</item 30>

<item 31>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 31>

<item 32>
This Ain't No Rag, It's a Flag
"This Ain't No Rag, It's a Flag", is a song written and performed by the Charlie Daniels Band and released as a bonus track on their 2001 album "Live!". It was
released in November 2001 as the first and only single from the live album. This song was written in response to the September 11 attacks. Its peak position was
number 33 on the US Country charts. The song is his highest-charted single since 1989's "Simple Man".
</item 32>

<item 33>
Battle of Stoney Creek
Battle of Stoney Creek Part of the War of 1812 Battle of Stoney Creek as portrayed by C.W. Jefferys Date 6 June 1813 Location present day Stoney Creek, Ontario
Result British victory Belligerents United Kingdom United States Commanders and leaders John Vincent John Harvey John Chandler (WIA) (POW) William H. Winder
(POW) Strength 700 3,400 of which 1,328 engaged Casualties and losses 23 killed 136 wounded 52 captured 3 missing 16 killed 38 wounded 100 captured
</item 33>

<item 34>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 34>

<item 35>
John Blair Smith Todd
John Blair Smith Todd (April 4, 1814 – January 5, 1872) was a Delegate from Dakota Territory to the United States House of Representatives and a general in the
Union Army during the American Civil War.
</item 35>

<item 36>
Weston, Dunn County, Wisconsin
Weston is a town in Dunn County, Wisconsin, United States. The population was 630 at the 2000 census. The unincorporated communities of Comfort and Weston are
located in the town. The unincorporated community of Hatchville is also located partially in the town.
</item 36>

<item 37>
Louis F. Burns
Louis Francis Burns (January 2, 1920 – May 20, 2012) (Osage) was an American historian, author, and teacher, a leading expert on the history, mythology and
culture of the Osage Nation. Burns wrote more than a dozen books and scholarly works on the Osage people. In 2002 he was inducted into the Oklahoma Historians
Hall of Fame.
</item 37>

<item 38>
Whiskeytown, California
Whiskeytown is an unincorporated community in Shasta County, California, United States. The ZIP Code is 96095. The community is inside area code 530. Although
once a bustling mining town, there are very few people living in Whiskeytown as of today. The entire town of Whiskeytown was flooded to make way for Whiskeytown
Lake in 1962. The ZIP Code of 96095 is now defunct as it has been taken over by ZIP Code 96033 in nearby French Gulch. The town of Whiskeytown is now properly
part of French Gulch as the original post office and store (that were moved to higher ground in 1962) closed after 40 years. But Whiskeytown appears on many
maps. All that remains is the relocated store, a few residences, mostly occupied by National Recreation Area personnel, and old mines that are above the water
level of the lake. Whiskeytown is registered as a California Historical Landmark.
</item 38>

<item 39>
Hardin Bigelow
Hardin Bigelow (1809 in Michigan Territory – November 27, 1850 in San Francisco, California) was the first elected mayor of the city of Sacramento, California,
which was known then as "Sacramento City." Bigelow's efforts to construct Sacramento's first levees won him enough support to become mayor in Sacramento's first
mayoral elections in February 1850. Bigelow served seven months, from April to November, before succumbing to cholera; while he was mayor, Sacramento averted
disaster in a potentially devastating flood, but fell victim to a series of April fires, a riot, and a cholera epidemic.
</item 39>

<item 40>
Gerold C. Dunn
Gerold Camarillo Dunn (July 11, 1911 – July 19, 1980) was an American attorney and jurist, who served as an Associate Justice of the California Court of Appeal
for the Second Appellate District in Division 4 from 1968 to 1977 and a Judge of the Los Angeles County Superior Court from 1967 to 1968. Dunn was appointed to
both posts by California Governor Ronald Reagan.
</item 40>

<item 41>
G. Homer Durham
George Homer Durham (February 4, 1911 – January 10, 1985) was an American academic administrator and was a general authority of The Church of Jesus Christ of
Latter-day Saints (LDS Church) from 1977 until his death.
</item 41>

<item 42>
Inland Revenue
The Inland Revenue was, until April 2005, a department of the British Government responsible for the collection of direct taxation, including income tax,
national insurance contributions, capital gains tax, inheritance tax, corporation tax, petroleum revenue tax and stamp duty. More recently, the Inland Revenue
also administered the Tax Credits schemes, whereby monies, such as Working Tax Credit (WTC) and Child Tax Credit (CTC), are paid by the Government into a
recipient's bank account or as part of their wages. The Inland Revenue was also responsible for the payment of child benefit.
</item 42>

<item 43>
Dad's Army
The show's theme tune, ``Who do you think you are kidding, Mr Hitler? ''was Jimmy Perry's idea, intended as a gentle pastiche of wartime songs. It was the only
pastiche in the series, as the other music used was contemporary to the 1940s. Perry wrote the lyrics himself and composed the music with Derek Taverner. Perry
persuaded one of his childhood idols, wartime entertainer Bud Flanagan, to sing the theme for 100 guineas. Flanagan died less than a year after the recording.
At the time it was widely believed to be a wartime song.
</item 43>

<item 44>
Lamb of God (band)
In 1994, guitarists Mark Morton and Matt Conner, bassist John Campbell and drummer Chris Adler started a band named Burn the Priest. The band members knew each
other from the college they were all attending, Virginia Commonwealth University, in Richmond, Virginia. Morton and Conner left the band soon after its
inception to pursue a master's degree and work on other bands respectively. Adler and Campbell replaced Morton with Abe Spear. For the next five years, the band
practiced in Richmond and around Virginia. In 1995, the band released its self-titled first demo. After the demo, Burn the Priest recorded two split EPs with
Agents of Satan and ZED respectively. After the band's first three demos, Burn the Priest added vocalist Randall Blythe to its line up.
</item 44>

<item 45>
Suetonius Grant Heatly
Suetonius Grant Heatly (sometimes spelled as "Heatley") (1751–1793) was a judge employed by the British East India Company and, with John Sumner, established
what is considered to be the first coal mine in India.
</item 45>

<item 46>
Arthur William Garnett
Arthur William Garnett (1829–1861) was an English military and civil engineer in India from the time of the Second Anglo-Sikh War until just after the Indian
Rebellion of 1857.
</item 46>

<item 47>
Battle of Bunker Hill
400 3,000 + Casualties and losses 115 killed, 305 wounded, 30 captured (20 POWs died) Total: 450 19 officers killed 62 officers wounded 207 soldiers killed 766
soldiers wounded Total: 1,054
</item 47>

<item 48>
Billy Goat Tavern
The first location, at 1855 W. Madison St., was opened in 1934 when William ``Billy Goat ''Sianis bought the Lincoln Tavern, near Chicago Stadium, for $205 with
a bounced check (he made good on it with the proceeds from the first weekend they were open). When the 1944 Republican National Convention came to town, he
posted a sign saying`` No Republicans allowed,'' causing the place to be packed with Republicans demanding to be served. Of course, a great deal of publicity
followed, which Sianis characteristically took advantage of.
</item 48>

<item 49>
Hanged, drawn and quartered
Although the Act of Parliament defining high treason remains on the United Kingdom's statute books, during a long period of 19th - century legal reform the
sentence of hanging, drawing, and quartering was changed to drawing, hanging until dead, and posthumous beheading and quartering, before being abolished in
England in 1870. The death penalty for treason was abolished in 1998.
</item 49>

<item 50>
James Hannell
James Hannell (1 December 1813 – 31 December 1876) was an auctioneer, publican, and Australian politician elected as a member of the New South Wales Legislative
Assembly, the first Mayor of Newcastle, and the first Mayor of Wickham.
</item 50>

<item 51>
David A. Johnston
David Alexander Johnston (December 18, 1949 – May 18, 1980) was an American United States Geological Survey (USGS) volcanologist who was killed by the 1980
eruption of Mount St. Helens in Washington. A principal scientist on the USGS monitoring team, Johnston was killed in the eruption while manning an observation
post away on the morning of May 18, 1980. He was the first to report the eruption, transmitting "Vancouver! Vancouver! This is it!" before he was swept away by
a lateral blast. Despite a thorough search, Johnston's body was never found, but state highway workers discovered remnants of his USGS trailer in 1993.
</item 51>

<item 52>
Aberdeen
The Aberdeen area has seen human settlement for at least 8,000 years. The city began as two separate burghs: Old Aberdeen at the mouth of the river Don; and New
Aberdeen, a fishing and trading settlement, where the Denburn waterway entered the river Dee estuary. The earliest charter was granted by William the Lion in
1179 and confirmed the corporate rights granted by David I. In 1319, the Great Charter of Robert the Bruce transformed Aberdeen into a property-owning and
financially independent community. Granted with it was the nearby Forest of Stocket, whose income formed the basis for the city's Common Good Fund which still
benefits Aberdonians. During the Wars of Scottish Independence, Aberdeen was under English rule, so Robert the Bruce laid siege to Aberdeen Castle before
destroying it in 1308, followed by the massacring of the English garrison. The city was burned by Edward III of England in 1336, but was rebuilt and extended.
The city was strongly fortified to prevent attacks by neighbouring lords, but the gates were removed by 1770.
</item 52>

<item 53>
Australia Day
1818 was the 30th anniversary of the founding of the colony, and Governor Lachlan Macquarie chose to acknowledge the day with the first official celebration.
The Governor declared that the day would be a holiday for all government workers, granting each an extra allowance of ``one pound (c. 450g) of fresh meat '',
and ordered a 30 - gun salute at Dawes Point -- one for each year that the colony had existed. This began a tradition that was retained by the Governors that
were to follow.
</item 53>

<item 54>
Dana MacDuff
He and his older brother, Brandon R. MacDuff (born 1954), a 1972 graduate of Blair High School, have formed Oakdale Pictures, a production company in Reno.
</item 54>

<item 55>
Battle of Bunker Hill
The battle was a tactical, though somewhat Pyrrhic victory for the British, as it proved to be a sobering experience for them, involving many more casualties
than the Americans had incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular
army troops in battle. Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties
were comparatively much fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 55>

<item 56>
Charles Henry Turner (painter)
Charles Henry Francis Turner (7 August 1848 – 24 November 1908) was an American watercolourist and oil painter of landscapes, portraits, illustrations, and
genre scenes, who from 1877 studied with Otto Grundmann (1844–1890), founder of the "Boston School", at the Boston Museum of Fine Arts School. Turner was a
member of the Unity Art Club and the Boston Art Club, of which he later became president.
</item 56>

<item 57>
David Ferguson Hunter
Hunter was 26 years old, and a corporal in the 1/5th Battalion, The Highland Light Infantry, British Army during the First World War when the following deed
took place for which he was awarded the VC on 23 October 1918.
</item 57>

<item 58>
Cork (city)
Cork features architecturally notable buildings originating from the Medieval to Modern periods. The only notable remnant of the Medieval era is the Red Abbey.
There are two cathedrals in the city; St. Mary's Cathedral and Saint Fin Barre's Cathedral. St Mary's Cathedral, often referred to as the North Cathedral, is
the Catholic cathedral of the city and was begun in 1808. Its distinctive tower was added in the 1860s. St Fin Barre's Cathedral serves the Protestant faith and
is possibly the more famous of the two. It is built on the foundations of an earlier cathedral. Work began in 1862 and ended in 1879 under the direction of
architect William Burges.
</item 58>

<item 59>
Royal Edinburgh Military Tattoo
The first public military tattoo in Edinburgh was entitled ``Something About a Soldier ''and took place at the Ross Bandstand, Princes Street Gardens, in 1949.
The first official Edinburgh Military Tattoo was held in 1950 with eight items in the programme. It drew some 6,000 spectators seated in simple bench and
scaffold structures around the north, south, and east sides of the Edinburgh Castle esplanade. In 1952, the capacity of the stands was increased to accommodate
a nightly audience of 7,700, allowing 160,000 to watch the multiple live performances.
</item 59>

<item 60>
Warren, Kentucky
Warren is an unincorporated community and coal town in Knox County, Kentucky, United States. It was also known as Cumberland Station.
</item 60>

<item 61>
William B. Travis
William Barret "Buck" Travis (August 1, 1809 – March 6, 1836) was a 19th-century American lawyer and soldier. At the age of 26, he was a lieutenant colonel in
the Texas Army. He died at the Battle of the Alamo during the Texas Revolution. Travis County and Travis Park were named after him for being the commander of
the Republic of Texas at the Battle of the Alamo.
</item 61>

<item 62>
John Young (Canadian politician)
John Young (11 March 1811 – 12 April 1878) was a member of the Legislative Assembly of the Province of Canada and a member of Parliament of the House of Commons
of Canada.
</item 62>

<item 63>
Fire (Arthur Brown song)
``Fire ''is a 1968 song written by Arthur Brown, Vincent Crane, Mike Finesilver and Peter Ker. Performed by The Crazy World of Arthur Brown, it was released as
a single and on the band's debut album, also called The Crazy World of Arthur Brown. The single reached no. 1 in the United Kingdom (in August 1968) and in
Canada. In October, it reached No. 2 in the United States Billboard charts and No. 19 in Australia. It also reached No. 3 in Germany, No. 4 in France, No. 6 in
the Netherlands, No. 7 in Austria, No. 8 in Ireland, and No. 18 in Finland.`` Fire'' sold over one million copies, and was awarded a gold disc.
</item 63>

<item 64>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 64>

<item 65>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 65>

<item 66>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 66>

<item 67>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 67>

<item 68>
Muirhead Bone
Muirhead Bone was born in Glasgow. His parents were the journalist David Drummond Bone (1841–1911) and his wife, Elizabeth Millar Crawford (1847–1886). His
brothers included the journalist James Bone, and the author and mariner Captain Sir David Bone. Muirhead Bone qualified as an architect, before turning to art
and studying at the Glasgow School of Art, originally at evening classes. He began printmaking in 1898, and although his first known print was a lithograph, he
is better known for his etchings and drypoints. His subject matter was principally related to landscapes and architecture, which included urban construction and
demolition sites, Gothic cathedrals and Norman buildings. One of his first exhibited prints was a scene of Ayr Harbour, and the collection of his work held by
the British Museum records his other works based in South Ayrshire, between 1898 and 1916. In 1900 he tried to run art classes in Ayr, from newly built premises
at Wellington Chambers.
</item 68>

<item 69>
John Breathitt
John Breathitt (September 9, 1786 – February 21, 1834) was the 11th Governor of Kentucky. He was the first Democrat to hold this office and was the second
Kentucky governor to die in office. Shortly after his death, Breathitt County, Kentucky was created and named in his honor.
</item 69>

<item 70>
Darlington United Methodist Church
Darlington United Methodist Church is located in Darlington, Maryland. It is a pre Civil War structure, built in 1852, with white siding, large windows, and
many historically original architecture. It is a church within the Baltimore Washington Conference of the United Methodist Church. It is also one of two
churches part of the Darlington Methodist Charge, the other being Dublin United Methodist Church in Street, Maryland. Prior to July 2014, the church shared
pastors with Rock Run United Methodist Church, located in nearby Level, Maryland. There was a third sister church, Thomas Run Church which closed its doors in
1945.
</item 70>

<item 71>
Justin Tuveri
Justin Tuveri (May 13, 1898 – October 5, 2007) was, at age 109, one of the last Italian veterans of the First World War and a French citizen at the time of his
death.
</item 71>

<item 72>
History of taxation in the United States
The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution.
The independent nation collected taxes on imports (``tariffs ''), whiskey, and (for a while) on glass windows. States and localities collected poll taxes on
voters and property taxes on land and commercial buildings. There are state and federal excise taxes. State and federal inheritance taxes began after 1900,
while the states (but not the federal government) began collecting sales taxes in the 1930s. The United States imposed income taxes briefly during the Civil War
and the 1890s. In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.
</item 72>

<item 73>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 73>

<item 74>
John Peter Altgeld
John Peter Altgeld (December 30, 1847 – March 12, 1902) was an American politician and the 20th Governor of Illinois, serving from 1893 until 1897. He was the
first Democrat to govern that state since the 1850s. A leading figure of the Progressive movement, Altgeld signed workplace safety and child labor laws,
pardoned three of the men convicted in the Haymarket Affair, and rejected calls in 1894 to break up the Pullman strike by force. In 1896 he was a leader of the
progressive wing of the Democratic Party, opposing President Grover Cleveland and the conservative Bourbon Democrats. He was defeated for reelection in 1896 in
an intensely fought, bitter campaign.
</item 74>

<item 75>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 75>

<item 76>
John Darling and Son
John Darling and Son was an Australian wheat merchant and flour milling company founded in Adelaide, South Australia, for many years the largest in Australia.
It was founded by John Darling Sr. (1831–1905), a businessman of Scottish origin, and Member of Parliament for 25 years. He was succeeded by his eldest son,
John Darling, Jr. (1852–1914), also a Member of Parliament, then by Harold Gordon Darling. It was registered as a private company in Victoria in 1953 with three
directors: Norman Darling, Leonard Darling, and Leonard Gordon Darling.
</item 76>

<item 77>
Dillon Beach, California
Dillon Beach is a census-designated place (CDP) in Marin County, California, United States. Dillon Beach is located west of Tomales, at an elevation of 89 feet
(27 m). The population was 283 at the 2010 census. Dillon Beach was named after the founder, George Dillon, who settled there in 1858. The area includes a
public access beach, as well as a private beach resort, the only private beach in California.
</item 77>

<item 78>
Royal Dublin Fusiliers
The Royal Dublin Fusiliers was an Irish infantry Regiment of the British Army created in 1881, one of eight Irish regiments raised and garrisoned in Ireland,
with its home depot in Naas. The Regiment was created by the amalgamation of two British Army regiments in India, the Royal Bombay Fusiliers and Royal Madras
Fusiliers, with Dublin and Kildare militia units as part of the Childers Reforms that created larger regiments and linked them with "Regimental Districts". Both
regular battalions of the Regiment fought in the Second Boer War. In the First World War, a further six battalions were raised and the regiment saw action on
the Western Front, the Mediterranean, and the Middle East. In the course of the war three Victoria Cross were awarded.
</item 78>

<item 79>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 79>

<item 80>
Fire and Rain (song)
``Fire and Rain ''is a folk rock song written and performed by James Taylor. Released on Warner Bros. Records as a single from his second album, Sweet Baby
James, in February 1970, the song follows Taylor's reaction to the suicide of Suzanne Schnerr, a childhood friend, and his experiences with drug addiction and
fame. After its release,`` Fire and Rain'' peaked at number two on RPM's Canada Top Singles chart and at number three on the Billboard Hot 100.
</item 80>

<item 81>
Spontaneous human combustion
In December 2010, the death of Michael Faherty in County Galway, Ireland, was recorded as ``spontaneous combustion ''by the coroner. The doctor, Ciaran
McLoughlin, made this statement at the inquiry into the death:`` This fire was thoroughly investigated and I'm left with the conclusion that this fits into the
category of spontaneous human combustion, for which there is no adequate explanation.''
</item 81>

<item 82>
Burnt Pine
Burnt Pine (Norfuk language "Ban Pain") is the largest town on Norfolk Island (in the Pacific Ocean located between Australia, New Zealand and New Caledonia).
It is the main commercial hub of the island, and travel from one side of the island to another generally involves passing through Burnt Pine as the island's
sole thoroughfare runs through the town's centre.
</item 82>

<item 83>
Benjamin C. Wilder House
The Benjamin C. Wilder House is an historic house at 1267 Main Street (Maine State Route 164) in Washburn, Maine. Built about 1852, it is a well-preserved
example of mid-19th century vernacular architecture in northern Aroostook County, built in the first decade after widespread settlement began of the area. The
house was listed on the National Register of Historic Places in 1987. It is now owned by the local Salmon Brook Historical Society and operated as a historic
house museum.
</item 83>

<item 84>
Robert Summers (artist)
Robert Temple Summers II, is an American artist, (born August 13, 1940) in Cleburne, Texas. Summers, who works as a painter and sculptor, has created prominent
bronze works displayed in places such as the Texas Ranger Hall of Fame Museum, the Dallas Pioneer Park the Loews Anatole Hotel, Fair Park, Los Angeles
International Airport, and Plano Texas' Baccus Plaza .
</item 84>

<item 85>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 85>

<item 86>
John Trumbull Birthplace
The John Trumbull Birthplace, also known as the Governor Jonathan Trumbull House, is a historic house museum on the Lebanon Green in Lebanon, Connecticut. Built
in 1735 by Joseph Trumbull as a wedding present for his son Jonathan (1710-1785), the house was a center of political and military strategy during the American
Revolutionary War, when Jonathan Trumbull was Governor of Connecticut. It was also the birthplace of John Trumbull (1756-1843), an artist known for his
depictions of the war and its people. The house was designated a National Historic Landmark in 1965.
</item 86>

<item 87>
Staithes group
The group contained renowned artists such as Laura Knight (who kept a studio in the village with her husband and fellow painter Harold Knight), Frederick W.
Jackson, Edward E. Anderson, Joseph R. Bagshawe, Thomas Barrett and James W. Booth.
</item 87>

<item 88>
John Doby Kennedy
John Doby Kennedy (January 5, 1840 – April 14, 1896) was a general in the Confederate States Army during the American Civil War, as well as a post-war planter,
attorney, politician, and the 57th Lieutenant Governor of South Carolina serving under Governor Johnson Hagood.
</item 88>

<item 89>
History of the internal combustion engine
Various scientists and engineers contributed to the development of internal combustion engines. In 1791 2, John Barber developed a turbine. In 1794 Thomas Mead
patented a gas engine. Also in 1794 Robert Street patented an internal combustion engine, which was also the first to use liquid fuel (gasoline), and built an
engine around that time. In 1798, John Stevens designed the first American internal combustion engine. In 1807, French engineers Nicéphore (who went on to
invent photography) and Claude Niépce ran a prototype internal combustion engine, using controlled dust explosions, the Pyréolophore. This engine powered a boat
on the Saône river, France. The same year, the Swiss engineer François Isaac de Rivaz built an internal combustion engine ignited by electric spark. In 1823,
Samuel Brown patented the first internal combustion engine to be applied industrially.
</item 89>

<item 90>
Capital gains tax in Australia
A capital gains tax (CGT) was introduced in Australia on 20 September 1985, one of a number of tax reforms by the Hawke / Keating government. The CGT applied
only to assets acquired on or after that date, with gains (or losses) on assets owned on that date, called pre-CGT assets, not being subject to a CGT. In
calculating the capital gain, the cost of assets held for 1 year or more was indexed by the consumer price index (CPI). This meant the part of a gain due to
inflation was not taxed. Indexation was not used if an asset was held for less than 12 months or a sale results in a capital loss. Also, an averaging process
was used to calculate the CGT. 20% of a taxpayer's net capital gain was included in income to calculate the taxpayer's average tax rate, and the rate was then
applied to all the taxpayer's gross income (i.e., including the capital gain in full). So if a large capital gain were to push a taxpayer into a higher tax
bracket in the tax year of sale, the brackets was stretched out, allowing the taxpayer to be taxed at their average tax rate.
</item 90>

<item 91>
First Anglo-Burmese War
Fifteen thousand European and Indian soldiers died, together with an unknown number of Burmese military and civilian casualties. The high cost of the campaign
to the British, 5–13 million pounds sterling (£413 million – £1.07 billion as of 2018), contributed to a severe economic crisis in British India which cost the
East India Company its remaining privileges.For the Burmese Empire, it was the beginning of the end of their independence. The Third Burmese Empire, for a brief
time the terror of British India, was crippled and no longer a threat to the eastern frontier of British India. The Burmese would be crushed for years to come
by repaying the heavy indemnity of one million pounds (then US$5 million), a large sum at that time. The British would wage two more wars against a
much-weakened Burma, and swallow up the entire country by 1885.
</item 91>

<item 92>
Raid on Richmond
Prior to the beginning of the raid, Thomas Jefferson, the then - Governor of Virginia, had moved the capital of Virginia from Williamsburg to Richmond, because
of its strategically central, defensible location. In the event of an attack, Jefferson moved all of the town's military supplies to a foundry five miles
outside of Richmond. Little did Jefferson know how big of an attack would soon follow.
</item 92>

<item 93>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 93>

<item 94>
John Crockett (frontiersman)
John Crockett (circa 1753 – after 1802) was an American frontiersman and soldier, and the father of David "Davy" Crockett.
</item 94>

<item 95>
Arthur Loftus Tottenham
Arthur Loftus Tottenham (5 April 1838 – 4 December 1887) was a landowner and Conservative politician who sat in the House of Commons from 1880 to 1887.
</item 95>

<item 96>
2013 Dunedin mayoral election
The 2013 Dunedin mayoral election was held on Saturday, 12 October 2013 and was conducted under the single transferable voting system. Dave Cull, Dunedin's 57th
mayor, was re-elected after seeing off eight challengers.
</item 96>

<item 97>
Daylight saving time
The war's end swung the pendulum back. Farmers continued to dislike DST, and many countries repealed it after the war. Britain was an exception: it retained DST
nationwide but over the years adjusted transition dates for several reasons, including special rules during the 1920s and 1930s to avoid clock shifts on Easter
mornings. The US was more typical: Congress repealed DST after 1919. President Woodrow Wilson, like Willett an avid golfer, vetoed the repeal twice but his
second veto was overridden. Only a few US cities retained DST locally thereafter, including New York so that its financial exchanges could maintain an hour of
arbitrage trading with London, and Chicago and Cleveland to keep pace with New York. Wilson's successor Warren G. Harding opposed DST as a "deception".
Reasoning that people should instead get up and go to work earlier in the summer, he ordered District of Columbia federal employees to start work at 08:00
rather than 09:00 during summer 1922. Some businesses followed suit though many others did not; the experiment was not repeated.
</item 97>

<item 98>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 98>

<item 99>
John, King of England
John remained Lord of Ireland throughout his reign. He drew on the country for resources to fight his war with Philip on the continent. Conflict continued in
Ireland between the Anglo-Norman settlers and the indigenous Irish chieftains, with John manipulating both groups to expand his wealth and power in the country.
During Richard's rule, John had successfully increased the size of his lands in Ireland, and he continued this policy as king. In 1210 the king crossed into
Ireland with a large army to crush a rebellion by the Anglo-Norman lords; he reasserted his control of the country and used a new charter to order compliance
with English laws and customs in Ireland. John stopped short of trying to actively enforce this charter on the native Irish kingdoms, but historian David
Carpenter suspects that he might have done so, had the baronial conflict in England not intervened. Simmering tensions remained with the native Irish leaders
even after John left for England.
</item 99>

<item 100>
State income tax
Nine U.S. states do not level a broad - based individual income tax. Some of these do tax certain forms of personal income:
</item 100>
=== END ITEM id=aab121301dfd94c6 ===

=== ITEM id=8a27f5b280ed9291 ===
Gold sentences and facts:
Sentence 0: The area of modern - day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd and parts of Eastern Arabia (Al - Ahsa) and Southern Arabia ('Asir). The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud. He united the four regions into a single state through a series of conquests beginning in 1902 with the capture of Riyadh, the ancestral home of his family, the House of Saud. Saudi Arabia has since been an absolute monarchy, effectively a hereditary dictatorship governed along Islamic lines. The ultraconservative Wahhabi religious movement within Sunni Islam has been called ``the predominant feature of Saudi culture '', with its global spread largely financed by the oil and gas trade. Saudi Arabia is sometimes called`` the Land of the Two Holy Mosques'' in reference to Al - Masjid al - Haram (in Mecca) and Al - Masjid an - Nabawi (in Medina), the two holiest places in Islam. As of 2013, the state had a total population of 28.7 million, of which 20 million were Saudi nationals and 8 million were foreigners. As of 2017, the population is 33 million. The state's official language is Arabic.
  Fact 0.0: The area of modern-day Saudi Arabia formerly consisted of four distinct regions: Hejaz, Najd, parts of Eastern Arabia (Al-Ahsa), and Southern Arabia ('Asir).
  Fact 0.1: The Kingdom of Saudi Arabia was founded in 1932 by Ibn Saud.
  Fact 0.2: Ibn Saud united the four regions into a single state.
  Fact 0.3: Ibn Saud united the four regions through a series of conquests beginning in 1902 with the capture of Riyadh.
  Fact 0.4: Riyadh was the ancestral home of Ibn Saud's family, the House of Saud.
  Fact 0.5: Saudi Arabia has since been an absolute monarchy.
  Fact 0.6: Saudi Arabia is effectively a hereditary dictatorship governed along Islamic lines.
  Fact 0.7: The ultraconservative Wahhabi religious movement within Sunni Islam has been called 'the predominant feature of Saudi culture'.
  Fact 0.8: The global spread of the Wahhabi movement is largely financed by the oil and gas trade.
  Fact 0.9: Saudi Arabia is sometimes called 'the Land of the Two Holy Mosques'.
  Fact 0.10: The name 'the Land of the Two Holy Mosques' refers to Al-Masjid al-Haram (in Mecca) and Al-Masjid an-Nabawi (in Medina).
  Fact 0.11: Mecca and Medina are the two holiest places in Islam.
  Fact 0.12: As of 2013, Saudi Arabia had a total population of 28.7 million.
  Fact 0.13: As of 2013, 20 million of Saudi Arabia's population were Saudi nationals.
  Fact 0.14: As of 2013, 8 million of Saudi Arabia's population were foreigners.
  Fact 0.15: As of 2017, Saudi Arabia's population is 33 million.
  Fact 0.16: The state's official language is Arabic.
Sentence 1: Shiraz is the economic center of southern Iran. The second half of the 19th century witnessed certain economic developments that greatly changed the economy of Shiraz. The opening of the Suez Canal in 1869 allowed the extensive import into southern Iran of inexpensive European factory-made goods, either directly from Europe or via India. Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton. Many of these export crops passed through Shiraz on their way to the Persian Gulf. Iranian long-distance merchants from Fars developed marketing networks for these commodities, establishing trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice. Industries such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate. Shirāz also has a major oil refinery and is also a major center for Iran's electronic industries. 53% of Iran's electronic investment has been centered in Shiraz.
  Fact 1.0: Shiraz is the economic center of southern Iran.
  Fact 1.1: The second half of the 19th century witnessed economic developments that greatly changed the economy of Shiraz.
  Fact 1.2: The opening of the Suez Canal in 1869 allowed extensive import into southern Iran of inexpensive European factory-made goods.
  Fact 1.3: The inexpensive European goods came either directly from Europe or via India.
  Fact 1.4: Farmers in unprecedented numbers began planting cash crops such as opium poppy, tobacco, and cotton.
  Fact 1.5: Many of these export crops passed through Shiraz on their way to the Persian Gulf.
  Fact 1.6: Iranian long-distance merchants from Fars developed marketing networks for these commodities.
  Fact 1.7: Iranian merchants from Fars established trading houses in Bombay, Calcutta, Port Said, Istanbul and even Hong Kong.
  Fact 1.8: Shiraz's economic base is in its provincial products, which include grapes, citrus fruits, cotton and rice.
  Fact 1.9: Industries in Shiraz such as cement production, sugar, fertilizers, textile products, wood products, metalwork and rugs dominate.
  Fact 1.10: Shiraz has a major oil refinery.
  Fact 1.11: Shiraz is a major center for Iran's electronic industries.
  Fact 1.12: 53% of Iran's electronic investment has been centered in Shiraz.
Sentence 2: The Kingdom of Saudi Arabia is a country situated in Southwest Asia, the largest country of Arabia, bordering the Persian Gulf and the Red Sea, north of Yemen. Its extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping (especially crude oil) through the Persian Gulf and Suez Canal. The kingdom occupies 80% of the Arabian Peninsula. Most of the country's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen (formerly two separate countries: the Yemen Arab Republic or North Yemen; and the People's Democratic Republic of Yemen or South Yemen) are undefined, so the exact size of the country remains unknown. The Saudi government estimate is at 2,217,949 square kilometres, while other reputable estimates vary between 2,149,690 and 2,240,000 sq. kilometres. Less than 1% of the total area is suitable for cultivation, and in the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
  Fact 2.0: The Kingdom of Saudi Arabia is a country situated in Southwest Asia.
  Fact 2.1: The Kingdom of Saudi Arabia is the largest country of Arabia.
  Fact 2.2: The Kingdom of Saudi Arabia borders the Persian Gulf and the Red Sea.
  Fact 2.3: The Kingdom of Saudi Arabia lies north of Yemen.
  Fact 2.4: Saudi Arabia's extensive coastlines on the Persian Gulf and Red Sea provide great leverage on shipping, especially crude oil, through the Persian Gulf and Suez Canal.
  Fact 2.5: The kingdom occupies 80% of the Arabian Peninsula.
  Fact 2.6: Most of Saudi Arabia's boundaries with the United Arab Emirates (UAE), Oman, and the Republic of Yemen are undefined.
  Fact 2.7: The Republic of Yemen was formerly two separate countries: the Yemen Arab Republic (North Yemen) and the People's Democratic Republic of Yemen (South Yemen).
  Fact 2.8: Because Saudi Arabia's boundaries are undefined, the exact size of the country remains unknown.
  Fact 2.9: The Saudi government estimates the country's area at 2,217,949 square kilometres.
  Fact 2.10: Other reputable estimates put the country's area between 2,149,690 and 2,240,000 sq. kilometres.
  Fact 2.11: Less than 1% of the total area of Saudi Arabia is suitable for cultivation.
  Fact 2.12: In the early 1990s, population distribution varied greatly among the towns of the eastern and western coastal areas, the densely populated interior oases, and the vast, almost empty deserts.
Sentence 3: Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
  Fact 3.0: 'Middle East' prevailed over 'Near East' after 'Near East' fell into disgrace in diplomatic and military circles.
  Fact 3.1: 'Near East' continues in some circles at the discretion of the defining agency or academic department.
  Fact 3.2: 'Near East' and 'Middle East' are not generally considered distinct regions as they were at their original definition.

Retrieved items:
<item 1>
Northwest Passage
For centuries, European explorers sought a navigable passage as a possible trade route to Asia. An ice - bound northern route was discovered in 1850 by the
Irish explorer Robert McClure; it was through a more southerly opening in an area explored by the Scotsman John Rae in 1854 that Norwegian Roald Amundsen made
the first complete passage in 1903 -- 1906. Until 2009, the Arctic pack ice prevented regular marine shipping throughout most of the year. Arctic sea ice
decline has rendered the waterways more navigable for ice navigation.
</item 1>

<item 2>
Red Sea
The Red Sea (also the Erythraean Sea) is a seawater inlet of the Indian Ocean, lying between Africa and Asia. The connection to the ocean is in the south
through the Bab el Mandeb strait and the Gulf of Aden. To the north lie the Sinai Peninsula, the Gulf of Aqaba, and the Gulf of Suez (leading to the Suez
Canal). The Red Sea is a Global 200 ecoregion. The sea is underlain by the Red Sea Rift which is part of the Great Rift Valley.
</item 2>

<item 3>
Normans
Norman cultural and military influence spread from these new European centres to the Crusader states of the Near East, where their prince Bohemond I founded the
Principality of Antioch in the Levant, to Scotland and Wales in Great Britain, to Ireland, and to the coasts of north Africa and the Canary Islands.
</item 3>

<item 4>
Near East
The regions in their inventory were Assyria, Chaldea, Mesopotamia, Persia, Armenia, Egypt, Arabia, Syria, Palestine, Ethiopia, Caucasus, Libya, Anatolia and
Abyssinia. Explicitly excluded is India. No mention is made of the Balkans.
</item 4>

<item 5>
Western Region (Ghana)
The Western Region is located in south Ghana, spreads from the Ivory Coast border in the west to the Central region in the east, includes the capital and large
twin city of Sekondi - Takoradi on the coast, coastal Axim, and a hilly inland area including Elubo. It includes Ghana's southernmost location, Cape Three
Points, where crude oil was discovered in commercial quantities in June 2007. The Western Region enjoys a long coastline that stretches from South Ghana's
border with Ivory Coast to the Western region's boundary with the Central Region on the east.
</item 5>

<item 6>
Near East
Subsequently with the disgrace of "Near East" in diplomatic and military circles, "Middle East" prevailed. However, "Near East" continues in some circles at the
discretion of the defining agency or academic department. They are not generally considered distinct regions as they were at their original definition.
</item 6>

<item 7>
Ottoman Empire
The economic structure of the Empire was defined by its geopolitical structure. The Ottoman Empire stood between the West and the East, thus blocking the land
route eastward and forcing Spanish and Portuguese navigators to set sail in search of a new route to the Orient. The Empire controlled the spice route that
Marco Polo once used. When Vasco da Gama bypassed Ottoman controlled routes and established direct trade links with India in 1498, and Christopher Columbus
first journeyed to the Bahamas in 1492, the Ottoman Empire was at its zenith.
</item 7>

<item 8>
Near East
One such institution is the Centre for the Study of Ancient Documents (CSAD) founded by and located centrally at Oxford University, Great Britain. Among its
many activities CSAD numbers "a long-term project to create a library of digitised images of Greek inscriptions." These it arranges by region. The Egypt and the
Near East region besides Egypt includes Cyprus, Persia and Afghanistan but not Asia Minor (a separate region).
</item 8>

<item 9>
Near East
The Encyclopædia Britannica defines the Near East as including Armenia, Azerbaijan, Bahrain, Cyprus, Egypt, Georgia, Iran, Iraq, Israel, Jordan, Kuwait,
Lebanon, Libya, Oman, Palestine, Qatar, Saudi Arabia, Sudan, Syria, Turkey, the United Arab Emirates, the West Bank, and Yemen. The Food and Agriculture
Organization (FAO) of the United Nations defines the region similarly, but also includes Afghanistan while excluding the countries of North Africa and the
Palestinian territories. According to the National Geographic Society, the terms Near East and Middle East denote the same territories and are 'generally
accepted as comprising the countries of the Arabian Peninsula, Cyprus, Egypt, Iraq, Iran, Israel, Jordan, Lebanon, Palestinian territories, Syria, and Turkey'.
</item 9>

<item 10>
Deuteronilus Mensae
Deuteronilus Mensae is a region on Mars 937 km across and centered at . It covers 344°–325° West and 40°–48° North. Deuteronilus region lies just to the north
of Arabia Terra and is included in the Ismenius Lacus quadrangle. It is along the dichotomy boundary, that is between the old, heavily cratered southern
highlands and the low plains of the northern hemisphere. The region contains flat-topped knobby terrain that may have been formed by glaciers at some time in
the past. Deuteronilus Mensae is to the immediate west of Protonilus Mensae and Ismeniae Fossae. Glaciers persist in the region in modern times, with at least
one glacier estimated to have formed as recently as 100,000 to 10,000 years ago. Recent evidence from the radar on the Mars Reconnaissance Orbiter has shown
that parts of Deuteronilus Mensae do indeed contain ice.
</item 10>
=== END ITEM id=8a27f5b280ed9291 ===
