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

=== ITEM id=45f24072c112f595 ===
Gold sentences and facts:
Sentence 0: "Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
  Fact 0.0: 'Dunn Dunn', produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, 'Units in the City'.
  Fact 0.1: Part of Shawty Lo's third single, 'Foolish,' is played at the end of 'Dunn Dunn'.
  Fact 0.2: At the end of the 'Dunn Dunn' video, 'to be continued' is seen on the screen.
Sentence 1: The discography of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia. Shawty Lo embarked on his career with the Southern hip hop group D4L. The discography consists of one studio album, one posthumous album, 15 mixtapes and 20 singles (including 12 as a featured artist).
  Fact 1.0: The discography is of Shawty Lo, an American hip hop recording artist from Atlanta, Georgia.
  Fact 1.1: Shawty Lo embarked on his career with the Southern hip hop group D4L.
  Fact 1.2: The discography consists of one studio album.
  Fact 1.3: The discography consists of one posthumous album.
  Fact 1.4: The discography consists of 15 mixtapes.
  Fact 1.5: The discography consists of 20 singles, including 12 as a featured artist.
Sentence 2: In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro. On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public buildings and possible Confederate assets destroyed.
  Fact 2.0: In 1864, Atlanta became the target of a major Union invasion, as feared by Jeremy F. Gilmer.
  Fact 2.1: The area now covered by metropolitan Atlanta was the scene of several fiercely contested battles.
  Fact 2.2: The battles in the area included the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
  Fact 2.3: On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta.
  Fact 2.4: Confederate Gen. John Bell Hood evacuated Atlanta after a five-week siege mounted by Union Gen. William Sherman.
  Fact 2.5: Confederate Gen. John Bell Hood ordered all public buildings and possible Confederate assets destroyed when he evacuated Atlanta.
Sentence 3: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution. The independent nation collected taxes on imports (``tariffs ''), whiskey, and (for a while) on glass windows. States and localities collected poll taxes on voters and property taxes on land and commercial buildings. There are state and federal excise taxes. State and federal inheritance taxes began after 1900, while the states (but not the federal government) began collecting sales taxes in the 1930s. The United States imposed income taxes briefly during the Civil War and the 1890s. In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.
  Fact 3.0: The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution.
  Fact 3.1: The independent nation collected taxes on imports ('tariffs'), whiskey, and (for a while) on glass windows.
  Fact 3.2: States and localities collected poll taxes on voters and property taxes on land and commercial buildings.
  Fact 3.3: There are state and federal excise taxes.
  Fact 3.4: State and federal inheritance taxes began after 1900.
  Fact 3.5: The states (but not the federal government) began collecting sales taxes in the 1930s.
  Fact 3.6: The United States imposed income taxes briefly during the Civil War and the 1890s.
  Fact 3.7: In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.

Retrieved items:
<item 1>
Born in the U.S.A. (song)
``Born in the U.S.A. ''is a 1984 song written and performed by Bruce Springsteen, and released on the album of the same name. One of Springsteen's best - known
singles, Rolling Stone ranked the song 275th on their list of`` The 500 Greatest Songs of All Time'', and in 2001, the RIAA's Songs of the Century placed the
song 59th (out of 365). The song addresses the harmful effects of the Vietnam War on Americans and the treatment of Vietnam veterans upon their return home. It
is an ironic retort to the indifference and hostility with which Vietnam veterans were met.
</item 1>

<item 2>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 2>

<item 3>
The Bronx
Starting in the 1970s, the Bronx often symbolized violence, decay, and urban ruin. The wave of arson in the South Bronx in the 1960s and 1970s inspired the
observation that "The Bronx is burning": in 1974 it was the title of both a New York Times editorial and a BBC documentary film. The line entered the
pop-consciousness with Game Two of the 1977 World Series, when a fire broke out near Yankee Stadium as the team was playing the Los Angeles Dodgers. Numerous
fires had previously broken out in the Bronx prior to this fire. As the fire was captured on live television, announcer Howard Cosell is wrongly remembered to
have said something like, "There it is, ladies and gentlemen: the Bronx is burning". Historians of New York City frequently point to Cosell's remark as an
acknowledgement of both the city and the borough's decline. A new feature-length documentary film by Edwin Pagan called Bronx Burning is in production in 2006,
chronicling what led up to the numerous arson-for-insurance fraud fires of the 1970s in the borough.
</item 3>

<item 4>
History of taxation in the United States
The history of taxation in the United States begins with the colonial protest against British taxation policy in the 1760s, leading to the American Revolution.
The independent nation collected taxes on imports (``tariffs ''), whiskey, and (for a while) on glass windows. States and localities collected poll taxes on
voters and property taxes on land and commercial buildings. There are state and federal excise taxes. State and federal inheritance taxes began after 1900,
while the states (but not the federal government) began collecting sales taxes in the 1930s. The United States imposed income taxes briefly during the Civil War
and the 1890s. In 1913, the 16th Amendment was ratified, permanently legalizing an income tax.
</item 4>

<item 5>
Daniel Dunklin
Daniel Dunklin (January 14, 1790 – August 25, 1844) was the fifth Governor of Missouri, serving from 1832 to 1836. He also served as the state's third
Lieutenant Governor. Dunklin is considered the "Father of Public Schools" in Missouri. Dunklin was also the father-in-law of Missouri Lieutenant Governor
Franklin Cannon. Dunklin County, in the Missouri bootheel, is named so in his honor.
</item 5>

<item 6>
Dunn Spur
Dunn Spur () is a prominent rock spur which descends from Mount Blackburn and extends for along the north side of Van Reeth Glacier, in the Queen Maud Mountains
of Antarctica. It was mapped by the United States Geological Survey from surveys and from U.S. Navy air photos, 1960–63, and was named by the Advisory Committee
on Antarctic Names for Thomas H. Dunn of U.S. Navy Squadron VX-6, an aircrewman on photographic aircraft over Antarctica on Operation Deep Freeze 1964, 1966 and
1967.
</item 6>

<item 7>
Where Dead Voices Gather
Where Dead Voices Gather is a book by Nick Tosches. It is, in part, a biography of Emmett Miller, one of the last minstrel singers. Just as importantly, it
depicts Tosches' search for information about Miller, about whom he initially wrote in his book "Country: The Twisted Roots of Rock and Roll". It is also a
study of minstrelsy and its connection to American folk music, country music, the blues and ultimately, rock and roll. In that way, it is a companion volume to
his other books of music journalism, "Country" and "Unsung Heroes of Rock N' Roll".
</item 7>

<item 8>
Thomas Clarke Rye
Thomas Clarke Rye (June 2, 1863September 12, 1953) was an American politician who served as Governor of Tennessee from 1915 to 1919. An ardent supporter of
prohibition of alcoholic beverages, he helped reunify the state's Democratic Party, which had been divided over the
</item 8>

<item 9>
This Ain't No Rag, It's a Flag
"This Ain't No Rag, It's a Flag", is a song written and performed by the Charlie Daniels Band and released as a bonus track on their 2001 album "Live!". It was
released in November 2001 as the first and only single from the live album. This song was written in response to the September 11 attacks. Its peak position was
number 33 on the US Country charts. The song is his highest-charted single since 1989's "Simple Man".
</item 9>

<item 10>
Ellen Dickson
Ellen Dickson (18194 July 1878) was an English composer who also used the pseudonym Dolores Dickson. She was born in Woolwich, England and died in Lyndhurst,
England.
</item 10>

<item 11>
Bartholomew Dillon
Sir Bartholomew Dillon (died 1533) was a leading Irish judge of the sixteenth century who held the offices of Chief Baron of the Irish Exchequer and Chief
Justice of the King's Bench in Ireland.
</item 11>

<item 12>
Fire and Water (sculpture)
Fire and Water is a public art work by American artist John Luttropp, located on the southwest side of Milwaukee, Wisconsin. The multi-element architectural
sculpture was created for the entrance of the Milwaukee Fire Department Engine Company #25 station. It is located at 300 S. 84th St.
</item 12>

<item 13>
Battle of Bunker Hill
The battle was a tactical victory for the British, but it proved to be a sobering experience for them, involving many more casualties than the Americans had
incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular army troops in battle.
Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties were comparatively much
fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 13>

<item 14>
Col. Crawford Burn Site Monument
The Colonel Crawford Burn Site Monument is a war monument in rural Wyandot County, Ohio, United States. Placed in the 1870s, it commemorates the death by
burning of Colonel William Crawford during the concluding years of the American Revolution. The stone monument itself was long the subject of local interest,
and it has been named a historic site.
</item 14>

<item 15>
Charles Chauncey Burr
Charles Chauncey Burr (1817–1883) was an American journalist, author, and publisher. A native of Maine, he became an intimate friend of Edgar Allan Poe and his
family, and published a number of magazines and newspapers.
</item 15>

<item 16>
History of taxation in the United States
Congress enacted an income tax in October 1913 as part of the Revenue Act of 1913, levying a 1% tax on net personal incomes above $3,000, with a 6% surtax on
incomes above $500,000. By 1918, the top rate of the income tax was increased to 77% (on income over $1,000,000, equivalent of 15,300,000 in 2012 dollars) to
finance World War I. The average rate for the rich however, was only 15%. The top marginal tax rate was reduced to 58% in 1922, to 25% in 1925 and finally to
24% in 1929. In 1932 the top marginal tax rate was increased to 63% during the Great Depression and steadily increased, reaching 94% (on all income over
$200,000, equivalent of 2,500,000 in 2012 dollars) in 1945. During World War II, Congress introduced payroll withholding and quarterly tax payments.
</item 16>

<item 17>
Whiskey River
"Whiskey River" is a song co-written and recorded by American country music singer Johnny Bush. He released the song in 1972 through RCA Victor and included it
on his album "Whiskey River". Bush later re-recorded the song in 1981 and released it through the Delta label, with "When My Conscience Hurts the Most" on the
b-side.
</item 17>

<item 18>
John Peter Altgeld
John Peter Altgeld (December 30, 1847 – March 12, 1902) was an American politician and the 20th Governor of Illinois, serving from 1893 until 1897. He was the
first Democrat to govern that state since the 1850s. A leading figure of the Progressive movement, Altgeld signed workplace safety and child labor laws,
pardoned three of the men convicted in the Haymarket Affair, and rejected calls in 1894 to break up the Pullman strike by force. In 1896 he was a leader of the
progressive wing of the Democratic Party, opposing President Grover Cleveland and the conservative Bourbon Democrats. He was defeated for reelection in 1896 in
an intensely fought, bitter campaign.
</item 18>

<item 19>
Hazel Miner
After her death, she became a national American heroine. Her actions were celebrated in a folk ballad and were published in many newspaper and magazine articles
in the subsequent decades.
</item 19>

<item 20>
Joseph Alsop
He was at work on a memoir when he died at his home in the Georgetown section of Washington, D.C., on August 28, 1989. He is buried at Indian Hill Cemetery,
Middletown, Connecticut. The memoir was published posthumously as "I've Seen the Best of It".
</item 20>

<item 21>
Denmark Place fire
The Denmark Place fire occurred on 16 August 1980 at 18 Denmark Place in Central London, United Kingdom. The fire, caused by arson, killed 37 people of eight
different nationalities, most of whom were Spanish or Latin American, who were patrons of two unlicensed bars in the building. At the time, "The Sunday Times"
suggested that it could be "the worst mass murder in British history".
</item 21>

<item 22>
Frank Synott
Francis Allen "Red" Synott (December 28, 1890 in Chatham, New Brunswick – October 12, 1945 in Boston, Massachusetts) was an ice hockey star of the early 1920s,
playing on the first two United States hockey teams, and winning silver medals with them in 1920 and 1924. Besides the Olympics, he won a world championship
with the U.S. in 1920.
</item 22>

<item 23>
History of the United States
The American Revolutionary War began at Concord and Lexington in April 1775 when the British tried to seize ammunition supplies and arrest the Patriot leaders.
</item 23>

<item 24>
Tom Flannery
Tom Flannery (born July 12, 1966) is an American singer-songwriter and playwright from Scranton, Pennsylvania, United States. AllMusic has called him "one of
the most gifted songwriters to emerge at the turn of the century."
</item 24>

<item 25>
Daylight saving time
The war's end swung the pendulum back. Farmers continued to dislike DST, and many countries repealed it after the war. Britain was an exception: it retained DST
nationwide but over the years adjusted transition dates for several reasons, including special rules during the 1920s and 1930s to avoid clock shifts on Easter
mornings. The US was more typical: Congress repealed DST after 1919. President Woodrow Wilson, like Willett an avid golfer, vetoed the repeal twice but his
second veto was overridden. Only a few US cities retained DST locally thereafter, including New York so that its financial exchanges could maintain an hour of
arbitrage trading with London, and Chicago and Cleveland to keep pace with New York. Wilson's successor Warren G. Harding opposed DST as a "deception".
Reasoning that people should instead get up and go to work earlier in the summer, he ordered District of Columbia federal employees to start work at 08:00
rather than 09:00 during summer 1922. Some businesses followed suit though many others did not; the experiment was not repeated.
</item 25>

<item 26>
Spontaneous human combustion
In December 2010, the death of Michael Faherty in County Galway, Ireland, was recorded as ``spontaneous combustion ''by the coroner. The doctor, Ciaran
McLoughlin, made this statement at the inquiry into the death:`` This fire was thoroughly investigated and I'm left with the conclusion that this fits into the
category of spontaneous human combustion, for which there is no adequate explanation.''
</item 26>

<item 27>
G. Homer Durham
George Homer Durham (February 4, 1911 – January 10, 1985) was an American academic administrator and was a general authority of The Church of Jesus Christ of
Latter-day Saints (LDS Church) from 1977 until his death.
</item 27>

<item 28>
Dunn Center, North Dakota
Dunn Center is a city in Dunn County, North Dakota, United States. The population was 146 at the 2010 census. Dunn Center was founded in 1914.
</item 28>

<item 29>
Siege of Boston
In November 1775, Washington sent the 25 - year - old bookseller - turned - soldier Henry Knox to bring to Boston the heavy artillery that had been captured at
Fort Ticonderoga. In a technically complex and demanding operation, Knox brought many cannons to the Boston area by January 1776. In March 1776, these artillery
fortified Dorchester Heights (which overlooked Boston and its harbor), thereby threatening the British supply lifeline. The British commander William Howe saw
the British position as indefensible and withdrew the British forces in Boston to the British stronghold at Halifax, Nova Scotia, on March 17 (celebrated today
as Evacuation Day).
</item 29>

<item 30>
Battle of Bunker Hill
Battle of Bunker Hill Part of the American Revolutionary War Death of General Warren at the Battle of Bunker Hill by John Trumbull Date June 17, 1775 Location
Charlestown, Massachusetts 42 ° 22 ′ 34.9 ''N 71 ° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Coordinates: 42 ° 22 ′ 34.9 ''N 71
° 3 ′ 38.8'' W ﻿ / ﻿ 42.376361 ° N 71.060778 ° W ﻿ / 42.376361; - 71.060778 Result Pyrrhic British victory Territorial changes British capture Charlestown
Peninsula Belligerents United Colonies Connecticut Massachusetts New Hampshire Rhode Island Great Britain Commanders and leaders William Prescott Israel Putnam
Joseph Warren † John Stark William Howe Thomas Gage Sir Robert Pigot James Abercrombie † Henry Clinton Samuel Graves John Pitcairn † Strength ~ 2,400 3,000 +
Casualties and losses 115 killed,
</item 30>

<item 31>
John Trumbull Birthplace
The John Trumbull Birthplace, also known as the Governor Jonathan Trumbull House, is a historic house museum on the Lebanon Green in Lebanon, Connecticut. Built
in 1735 by Joseph Trumbull as a wedding present for his son Jonathan (1710-1785), the house was a center of political and military strategy during the American
Revolutionary War, when Jonathan Trumbull was Governor of Connecticut. It was also the birthplace of John Trumbull (1756-1843), an artist known for his
depictions of the war and its people. The house was designated a National Historic Landmark in 1965.
</item 31>

<item 32>
Atlanta in the American Civil War
In 1864, as feared by Jeremy F. Gilmer, Atlanta did indeed become the target of a major Union invasion. The area now covered by metropolitan Atlanta was the
scene of several fiercely contested battles, including the Battle of Peachtree Creek, the Battle of Atlanta, Battle of Ezra Church and the Battle of Jonesboro.
On September 1, 1864, Confederate Gen. John Bell Hood evacuated Atlanta, after a five - week siege mounted by Union Gen. William Sherman, and ordered all public
buildings and possible Confederate assets destroyed.
</item 32>

<item 33>
Louis F. Burns
Louis Francis Burns (January 2, 1920 – May 20, 2012) (Osage) was an American historian, author, and teacher, a leading expert on the history, mythology and
culture of the Osage Nation. Burns wrote more than a dozen books and scholarly works on the Osage people. In 2002 he was inducted into the Oklahoma Historians
Hall of Fame.
</item 33>

<item 34>
Thomas Tudor Tucker
Thomas Tudor Tucker (June 25, 1745 – May 2, 1828) was a Bermuda-born American physician and politician representing Charleston, South Carolina. He was elected
from South Carolina in both the Continental Congress and the U.S. House. He later was appointed as Treasurer of the United States and served from 1801 to his
death in 1828, establishing a record as the longest-serving Treasurer.
</item 34>

<item 35>
South Bronx
The phrase ``The Bronx is burning, ''attributed to Howard Cosell during Game 2 of the 1977 World Series featuring the New York Yankees and Los Angeles Dodgers,
refers to the arson epidemic caused by the total economic collapse of the South Bronx during the 1970s. During the game, as ABC switched to a generic helicopter
shot of the exterior of Yankee Stadium, an uncontrolled fire could clearly be seen burning in the ravaged South Bronx surrounding the park, leading Cosell to
intone,`` There it is, ladies and gentlemen, the Bronx is burning.''
</item 35>

<item 36>
Fire (Arthur Brown song)
``Fire ''is a 1968 song written by Arthur Brown, Vincent Crane, Mike Finesilver and Peter Ker. Performed by The Crazy World of Arthur Brown, it was released as
a single and on the band's debut album, also called The Crazy World of Arthur Brown. The single reached no. 1 in the United Kingdom (in August 1968) and in
Canada. In October, it reached No. 2 in the United States Billboard charts and No. 19 in Australia. It also reached No. 3 in Germany, No. 4 in France, No. 6 in
the Netherlands, No. 7 in Austria, No. 8 in Ireland, and No. 18 in Finland.`` Fire'' sold over one million copies, and was awarded a gold disc.
</item 36>

<item 37>
Battle of Bunker Hill
400 3,000 + Casualties and losses 115 killed, 305 wounded, 30 captured (20 POWs died) Total: 450 19 officers killed 62 officers wounded 207 soldiers killed 766
soldiers wounded Total: 1,054
</item 37>

<item 38>
Abraham Davenport
Abraham Davenport (1715 – November 20, 1789) was an American politician who served in the Connecticut Governor's Council during the American Revolution, and as
a colonel in the Connecticut state militia. He is famous for his response to his colleagues during New England's Dark Day, which many feared was a sign that the
Last Judgment was approaching. His response was: "I am against adjournment. The day of judgment is either approaching, or it is not. If it is not, there is no
cause for an adjournment; if it is, I choose to be found doing my duty. I wish therefore that candles may be brought."
</item 38>

<item 39>
Gerold C. Dunn
Gerold Camarillo Dunn (July 11, 1911 – July 19, 1980) was an American attorney and jurist, who served as an Associate Justice of the California Court of Appeal
for the Second Appellate District in Division 4 from 1968 to 1977 and a Judge of the Los Angeles County Superior Court from 1967 to 1968. Dunn was appointed to
both posts by California Governor Ronald Reagan.
</item 39>

<item 40>
Benjamin C. Wilder House
The Benjamin C. Wilder House is an historic house at 1267 Main Street (Maine State Route 164) in Washburn, Maine. Built about 1852, it is a well-preserved
example of mid-19th century vernacular architecture in northern Aroostook County, built in the first decade after widespread settlement began of the area. The
house was listed on the National Register of Historic Places in 1987. It is now owned by the local Salmon Brook Historical Society and operated as a historic
house museum.
</item 40>

<item 41>
Thomas Plunkett
Thomas Plunkett (1841 - March 10, 1885) was a color bearer during the American Civil War. He carried the banner of the 21st Regiment Massachusetts Volunteer
Infantry at the Battle of Fredericksburg when a cannon blast took away both of his arms and wounded him in the chest. He pressed the flag against his chest with
what remained of his arms and continued until one of the color guard took the flag from him so he could retire. Both of his arms were eventually amputated, and
it would take another two years for him to recover. For his actions during the battle Plunkett received the Medal of Honor. Battery Plunkett, a battery of two
4-inch rapid firing guns at Fort Warren on Georges Island in Boston Harbor (MA), was completed in 1899 and named in his honor.
</item 41>

<item 42>
Lewis A. Grant
Lewis Addison Grant (January 17, 1828 – March 20, 1918) was a teacher, lawyer, soldier in the Union Army during the American Civil War, and later United States
Assistant Secretary of War. He was among the leading officers from the state of Vermont, and received the Medal of Honor for "personal gallantry and
intrepidity."
</item 42>

<item 43>
Charles Henry Turner (painter)
Charles Henry Francis Turner (7 August 1848 – 24 November 1908) was an American watercolourist and oil painter of landscapes, portraits, illustrations, and
genre scenes, who from 1877 studied with Otto Grundmann (1844–1890), founder of the "Boston School", at the Boston Museum of Fine Arts School. Turner was a
member of the Unity Art Club and the Boston Art Club, of which he later became president.
</item 43>

<item 44>
Robert Summers (artist)
Robert Temple Summers II, is an American artist, (born August 13, 1940) in Cleburne, Texas. Summers, who works as a painter and sculptor, has created prominent
bronze works displayed in places such as the Texas Ranger Hall of Fame Museum, the Dallas Pioneer Park the Loews Anatole Hotel, Fair Park, Los Angeles
International Airport, and Plano Texas' Baccus Plaza .
</item 44>

<item 45>
Found Drowned
Found Drowned is an oil painting by George Frederic Watts, c. 1850, inspired by Thomas Hood's 1844 poem "The Bridge of Sighs".
</item 45>

<item 46>
Blues
The bassist and prolific songwriter and composer Willie Dixon played a major role on the Chicago blues scene. He composed and wrote many standard blues songs of
the period, such as ``Hoochie Coochie Man '',`` I Just Want to Make Love to You'' (both penned for Muddy Waters) and, ``Wang Dang Doodle ''and`` Back Door Man''
for Howlin 'Wolf. Most artists of the Chicago blues style recorded for the Chicago - based Chess Records and Checker Records labels. Smaller blues labels of
this era included Vee - Jay Records and J.O.B. Records. During the early 1950s, the dominating Chicago labels were challenged by Sam Phillips' Sun Records
company in Memphis, which recorded B.B. King and Howlin 'Wolf before he moved to Chicago in 1960. After Phillips discovered Elvis Presley in 1954, the Sun label
turned to the rapidly expanding white audience and started recording mostly rock' n 'roll.
</item 46>

<item 47>
Battle of Bunker Hill
The battle was a tactical, though somewhat Pyrrhic victory for the British, as it proved to be a sobering experience for them, involving many more casualties
than the Americans had incurred, including a large number of officers. The battle had demonstrated that inexperienced militia were able to stand up to regular
army troops in battle. Subsequently, the battle discouraged the British from any further frontal attacks against well defended front lines. American casualties
were comparatively much fewer, although their losses included General Joseph Warren and Major Andrew McClary, the final casualty of the battle.
</item 47>

<item 48>
Parker F. Dunn
Parker F. Dunn (August 8, 1890 – October 23, 1918) was an American soldier serving in the United States Army during World War I who received the Medal of Honor
for bravery.
</item 48>

<item 49>
Independence Day (United States)
Coincidentally, both John Adams and Thomas Jefferson, the only signers of the Declaration of Independence later to serve as Presidents of the United States,
died on the same day: July 4, 1826, which was the 50th anniversary of the Declaration. Although not a signer of the Declaration of Independence, James Monroe,
another Founding Father who was elected as President, also died on July 4, 1831. He was the third President in a row who died on the anniversary of
independence. Calvin Coolidge, the 30th President, was born on July 4, 1872; so far he is the only U.S. President to have been born on Independence Day.
</item 49>

<item 50>
Dunn Dunn
"Dunn Dunn", produced by Born Immaculate and DJ Pooh, is the second single from Shawty Lo's debut solo album, "Units in the City". Part of Shawty Lo's third
single, "Foolish," is played at the end. However, at the end of the video "to be continued" is seen on the screen.
</item 50>
=== END ITEM id=45f24072c112f595 ===

=== ITEM id=3aacb458c4b472b2 ===
Gold sentences and facts:
Sentence 0: He joined Barnsley in 1988 and played 80 league games for them, scoring 30 goals. Currie joined Nottingham Forest in January 1990, and made his debut for them on 3 February, although in August 1990 he moved again to join Oldham.
  Fact 0.0: Currie joined Barnsley in 1988 and played 80 league games for them, scoring 30 goals.
  Fact 0.1: Currie joined Nottingham Forest in January 1990.
  Fact 0.2: Currie made his debut for Nottingham Forest on 3 February.
  Fact 0.3: In August 1990 Currie moved again to join Oldham.
Sentence 1: Mido started his career with Zamalek in Egypt in 1999. He left the club for Gent of Belgium in 2000, where he won the Belgian Ebony Shoe. This led to a move to Dutch side Ajax in 2001, from where he joined Celta Vigo on loan in 2003. His next destination was Marseille in France and he left them for Italian side Roma in 2004. He joined English side Tottenham Hotspur on an 18 - month loan in 2005 and eventually joined the club permanently in 2006. He left the club in 2007 to join Middlesbrough, from whom he joined Wigan Athletic, Zamalek, West Ham United and Ajax on loan. In 2011, he rejoined Zamalek, before joining Barnsley in 2012. He also played for Egypt 51 times, scoring 20 goals. Mido retired from football in June 2013.
  Fact 1.0: Mido started his career with Zamalek in Egypt in 1999.
  Fact 1.1: Mido left Zamalek for Gent of Belgium in 2000.
  Fact 1.2: Mido won the Belgian Ebony Shoe at Gent.
  Fact 1.3: Mido moved to Dutch side Ajax in 2001.
  Fact 1.4: Mido joined Celta Vigo on loan from Ajax in 2003.
  Fact 1.5: Mido's next destination was Marseille in France.
  Fact 1.6: Mido left Marseille for Italian side Roma in 2004.
  Fact 1.7: Mido joined English side Tottenham Hotspur on an 18-month loan in 2005.
  Fact 1.8: Mido joined Tottenham Hotspur permanently in 2006.
  Fact 1.9: Mido left Tottenham Hotspur in 2007 to join Middlesbrough.
  Fact 1.10: Mido later joined Wigan Athletic, Zamalek, West Ham United and Ajax on loan.
  Fact 1.11: In 2011 Mido rejoined Zamalek.
  Fact 1.12: Mido joined Barnsley in 2012.
  Fact 1.13: Mido played for Egypt 51 times, scoring 20 goals.
  Fact 1.14: Mido retired from football in June 2013.

Retrieved items:
<item 1>
Marko Arnautović
Arnautović began his career in his native Austria playing in the youth teams for a number of clubs in the Vienna area before he signed a contract with Dutch
club Twente in 2006. He impressed at De Grolsch Veste and after a fine 2008–09 season he joined Italian giants Inter Milan on loan, where he made only three
appearances due to injury. He joined German side Werder Bremen in June 2010 and became a regular member of the first team. In September 2013, Arnautović joined
English side Stoke City. He spent four seasons in Stoke scoring 26 goals in 145 appearances. He joined West Ham United in July 2017 for a fee of £20 million.
</item 1>

<item 2>
David Bascome
David Bascome started his First Division soccer career at the age of 16 with North Village Rams in Bermuda. At 20 years of age, he signed his first professional
contract with the Harrisburg Heat of the National Professional Soccer League, USA. After 13 seasons of professional indoor soccer, Bascome won his first
Championship during his 2003–2004 campaign with the Baltimore Blast.
</item 2>

<item 3>
Junior Stanislas
He started his career in the youth team of West Ham United at the age of 10 in 2000. He signed a three-year academy contract in the summer of 2006, playing
regularly for the under-18 side and reserves. In November 2008, he joined League One club Southend United on a six-week loan. He made his first-team debut for
West Ham in March 2009, at the age of 19. He signed a three-and-a-half-year contract in April 2009.
</item 3>

<item 4>
Mido (footballer)
Mido started his career with Zamalek in Egypt in 1999. He left the club for Gent of Belgium in 2000, where he won the Belgian Ebony Shoe. This led to a move to
Dutch side Ajax in 2001, from where he joined Celta Vigo on loan in 2003. His next destination was Marseille in France and he left them for Italian side Roma in
2004. He joined English side Tottenham Hotspur on an 18 - month loan in 2005 and eventually joined the club permanently in 2006. He left the club in 2007 to
join Middlesbrough, from whom he joined Wigan Athletic, Zamalek, West Ham United and Ajax on loan. In 2011, he rejoined Zamalek, before joining Barnsley in
2012. He also played for Egypt 51 times, scoring 20 goals. Mido retired from football in June 2013.
</item 4>

<item 5>
West Ham United F.C.
Premier League: Home: 6 -- 0 v Barnsley 10 January 1998 Away: 5 -- 0 v Derby County 10 November 2007
</item 5>

<item 6>
David Endt
David Endt (born 6 May 1954) is a Dutch sports journalist, author and columnist. From 1997 to June 2013 he was the team manager of Ajax before Technical
Director Edwin van der Sar expressed that his services would no longer be required within the club.
</item 6>

<item 7>
Zavon Hines
Hines was born in Jamaica but has represented England at under-21 level. He began his career with West Ham United as a product of their youth team and has also
played for Burnley, Bradford City and on loan at Coventry City and Bournemouth.
</item 7>

<item 8>
George Hollis (footballer)
Born in Kenilworth, Warwickshire, Hollis deputised as Small Heath's goalkeeper for England international Chris Charsley, an amateur whose career in the
Birmingham City Police entailed his frequent absence from footballing duties. He made 49 appearances in all senior competitions, including 17 in Small Heath's
last season in the Football Alliance and 31 in their first two seasons in the Football League. In 1894, Hollis's amateur status was reinstated and he joined
Bournbrook F.C., retiring from the game in 1897.
</item 8>

<item 9>
Sten Ziegler
Sten Hugo Ziegler (born 30 May 1950 in Copenhagen) is a Danish former football player who played for Hvidovre IF in Denmark and Roda JC and Ajax in the
Netherlands. He played 25 games and scored one goal for the Danish national team from 1971 to 1981, and represented Denmark at the 1972 Summer Olympics football
tournament.
</item 9>

<item 10>
David Currie (footballer)
He joined Barnsley in 1988 and played 80 league games for them, scoring 30 goals. Currie joined Nottingham Forest in January 1990, and made his debut for them
on 3 February, although in August 1990 he moved again to join Oldham.
</item 10>
=== END ITEM id=3aacb458c4b472b2 ===

=== ITEM id=a5b5485d3c7e92d4 ===
Gold sentences and facts:
Sentence 0: 2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
  Fact 0.0: 2030: The Real Story of What Happens to America is a novel.
  Fact 0.1: 2030: The Real Story of What Happens to America is the first novel by Albert Brooks.
  Fact 0.2: Albert Brooks is an American actor.
  Fact 0.3: Albert Brooks is an American comedian.
Sentence 1: Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger (Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
  Fact 1.0: Albert Brooks acted in other writers' and directors' films during the 1980s and 1990s.
  Fact 1.1: Albert Brooks had a cameo in the opening scene of a film.
  Fact 1.2: In his cameo Albert Brooks played a driver whose passenger, Dan Aykroyd, has a shocking secret.
  Fact 1.3: Broadcast News is a hit film directed by James L. Brooks.
  Fact 1.4: Broadcast News was released in 1987.
  Fact 1.5: Albert Brooks was nominated for an Academy Award for Best Supporting Actor for Broadcast News.
  Fact 1.6: In Broadcast News Albert Brooks played an insecure, supremely ethical network TV reporter.
  Fact 1.7: In Broadcast News Albert Brooks's character asks the rhetorical question, 'Wouldn't this be a great world if insecurity and desperation made us more attractive?'
  Fact 1.8: Albert Brooks won positive notices for his role in 1998's Out of Sight.
  Fact 1.9: In Out of Sight Albert Brooks played an untrustworthy banker and ex-convict.

Retrieved items:
<item 1>
Albert Brooks
Albert Lawrence Brooks (born Albert Lawrence Einstein; July 22, 1947) is an American actor, filmmaker, author, and comedian. He received an Academy Award
nomination for Best Supporting Actor for 1987's Broadcast News and was widely praised for his performance in the 2011 film Drive. His voice acting credits
include Marlin in Finding Nemo (2003) and Finding Dory (2016), and recurring guest voices for The Simpsons, including Russ Cargill in The Simpsons Movie (2007).
He has directed, written, and starred in several comedy films, such as Modern Romance (1981), Lost in America (1985), and Defending Your Life (1991). He is also
the author of 2030: The Real Story of What Happens to America (2011).
</item 1>

<item 2>
List of actors nominated for two Academy Awards in the same year
Won Best Supporting Actress The Firm Nominated Emma Thompson Best Actress The Remains of the Day Nominated Best Supporting Actress In the Name of the Father
Nominated 2002 (75th) Julianne Moore Best Actress Far from Heaven Nominated Best Supporting Actress The Hours Nominated (77th) Jamie Foxx Best Actor Ray Academy
Award! Won Best Supporting Actor Collateral Nominated 2007 (80th) Cate Blanchett Best Actress Elizabeth: The Golden Age Nominated Best Supporting Actress I'm
Not There Nominated
</item 2>

<item 3>
Roy Dotrice
Roy Dotrice, OBE (born 26 May 1923) is a British actor known for his Tony Award - winning Broadway performance in the revival of A Moon for the Misbegotten.
Film audiences know him best for his role as Leopold Mozart in the Oscar - winning film Amadeus. He is also known for narrating the audio book versions of the A
Song of Ice and Fire series.
</item 3>

<item 4>
List of actors nominated for two Academy Awards in the same year
Year (Ceremony) Actor / Actress Category Film title used in nomination Result 1938 (11th) Fay Bainter Best Actress White Banners Nominated Best Supporting
Actress Jezebel Academy Award! Won 1942 (15th) Teresa Wright Best Actress The Pride of the Yankees Nominated Best Supporting Actress Mrs. Miniver Academy Award!
Won 1944 (17th) Barry Fitzgerald Best Actor Going My Way Nominated Best Supporting Actor Academy Award! Won 1982 (55th) Jessica Lange Best Actress Frances
Nominated Best Supporting Actress Tootsie Academy Award! Won 1988 (61st) Sigourney Weaver Best Actress Gorillas in the Mist Nominated Best Supporting Actress
Working Girl Nominated 1992 (65th) Al Pacino Best Actor Scent of a Woman Academy Award! Won Best Supporting Actor Glengarry Glen Ross Nominated 1993 (66th)
Holly Hunter Best Actress The Piano Academy Award!
</item 4>

<item 5>
Elizabeth Berg (author)
Berg was born in Saint Paul, Minnesota, USA, and lived in Boston prior to her residence in Chicago. She studied English at the University of Minnesota, but
later ended up with a nursing degree. Her writing career started when she won an essay contest in "Parents" magazine. Since her debut novel in 1993, her novels
have sold in large numbers and have received several awards and nominations, even though some critics have tagged them as sentimental. She won the New England
Book Awards in 1997.
</item 5>

<item 6>
Paul Allen
Allen and his sister Jody Allen together were the owners and executive producers of Vulcan Productions, a television and film production company headquartered
in Seattle within the entertainment division of Vulcan Inc. Their films have received various recognition, ranging from a Peabody to Independent Spirit Awards,
Grammys and Emmys. In 2014 alone, Allen's film, "We The Economy," won 12 awards including a Webby award for best Online News & Politics Series. The films have
also been nominated for Golden Globes and Academy Awards among many others. Vulcan Productions' films and documentary projects include "Far from Heaven" (2002),
"Hard Candy" (2005), "Rx for Survival: A Global Health Challenge" (2005), "Where God Left His Shoes" (2006), "" (2007), "This Emotional Life" (2010), "We The
Economy" (2014) "Racing Extinction" (2015) and Oscar-nominated "Body Team 12" (2015).
</item 6>

<item 7>
Nobel Prize in Literature
The Nobel Prize in Literature (Swedish: Nobelpriset i litteratur) has been awarded annually, since 1901, to an author from any country who has, in the words of
the will of Alfred Nobel, produced ``in the field of literature the most outstanding work in an ideal direction ''(original Swedish: den som inom litteraturen
har producerat det mest framstående verket i en idealisk riktning). Though individual works are sometimes cited as being particularly noteworthy, here`` work''
refers to an author's work as a whole. The Swedish Academy decides who, if anyone, will receive the prize in any given year. The academy announces the name of
the chosen laureate in early October. It is one of the five Nobel Prizes established by the will of Alfred Nobel in 1895; the others are the Nobel Prize in
Chemistry, Nobel Prize in Physics, Nobel Peace Prize, and Nobel Prize in Physiology or Medicine.
</item 7>

<item 8>
Miracle on 34th Street
Jack Albertson as Post Office Mail Sorter Harry Antrim as R.H. Macy Lela Bliss as Mrs. Shellhammer Jeff Corey as Reporter Mary Field as Dutch Girl's Adopted
Mother William Forrest as Dr. Rogers at Bellevue Alvin Greenman as Alfred Theresa Harris as Cleo, the Walkers' maid / housekeeper Percy Helton as Drunken Santa
Claus Herbert Heyes as Mr. Gimbel Robert Karnes as 2nd Bellevue Intern Snub Pollard as Mail - Bearing Court Officer Thelma Ritter as Peter's Mother James Seay
as Dr. Pierce, physician at the Brooks Memorial Home for the Aged
</item 8>

<item 9>
Gregory La Cava
Gregory La Cava (March 10, 1892 – March 1, 1952) was an American film director of Italian descent best known for his films of the 1930s, including "My Man
Godfrey" and "Stage Door", which earned him nominations for Academy Award for Best Director.
</item 9>

<item 10>
Nansen Refugee Award
The UNHCR Nansen Refugee Award is awarded annually by the United Nations High Commissioner for Refugees (UNHCR) to an individual, group, or organization in
recognition of outstanding service to the cause of refugees, displaced or stateless people. It was established in 1954.
</item 10>

<item 11>
Field of Dreams
Field of Dreams is a 1989 American fantasy - drama sports film directed by Phil Alden Robinson, who also wrote the screenplay, adapting W.P. Kinsella's novel
Shoeless Joe. It stars Kevin Costner, Amy Madigan, James Earl Jones, Ray Liotta and Burt Lancaster in his final role. It was nominated for three Academy Awards,
including for Best Original Score, Best Adapted Screenplay and Best Picture.
</item 11>

<item 12>
Thomas Mitchell (actor)
Thomas John Mitchell (July 11, 1892 -- December 17, 1962) was an American actor. Among his most famous roles in a long career are those of Gerald O'Hara in Gone
with the Wind, Doc Boone in Stagecoach, Uncle Billy in It's a Wonderful Life and Mayor Jonas Henderson in High Noon. Mitchell was the first male actor to win an
Oscar, an Emmy, and a Tony Award.
</item 12>

<item 13>
Primetime Emmy Award for Outstanding Supporting Actor in a Drama Series
Primetime Emmy Award for Outstanding Supporting Actor in a Drama Series Awarded for Outstanding Supporting Actor in a Drama Series Country United States
Presented by Academy of Television Arts & Sciences First awarded 1954 Currently held by John Lithgow, The Crown (2017) Website emmys.com
</item 13>

<item 14>
2030 (novel)
2030: The Real Story of What Happens to America is the first novel by American actor and comedian Albert Brooks.
</item 14>

<item 15>
The Big Broadcast
The Big Broadcast is a 1932 American Pre-Code musical comedy film directed by Frank Tuttle and starring Bing Crosby, Stuart Erwin, and Leila Hyams. Based on the
play "Wild Waves" by William Ford Manley, the film is about a radio-singer who becomes a popular hit with audiences, but takes a casual approach to his career.
A casual affair leads to his dismissal, but his career is saved by the station manager who buys the station and gives him his job back. The film co-stars George
Burns and Gracie Allen in supporting roles. "The Big Broadcast" was produced by Paramount Pictures and was the first in a series of four "Big Broadcast" movies.
</item 15>

<item 16>
Underground Secrets
Underground Secrets () is a 1991 Swedish drama film directed by Clas Lindberg. Lindberg won the award for Best Screenplay and was nominated for Best Director at
the 27th Guldbagge Awards.
</item 16>

<item 17>
John Burroughs Medal
The "John Burroughs Medal" , named for nature writer John Burroughs (1837–1921), is awarded each year in April by the John Burroughs Association to the author
of a book that the association has judged to be distinguished in the field of natural history. Only twice has the award been given to a work of fiction.
</item 17>

<item 18>
The Cube (film)
The Cube is an hour-long teleplay that aired on NBC's weekly anthology television show "NBC Experiment in Television" in 1969. The production was produced and
directed by puppeteer and filmmaker Jim Henson, and was one of several experiments with the live-action film medium which he conducted in the 1960s, before
focusing entirely on "The Muppets" and other puppet works. The screenplay was co-written by long-time Muppet writer Jerry Juhl.
</item 18>

<item 19>
The Day After Trinity
The Day After Trinity (a.k.a. The Day After Trinity: J. Robert Oppenheimer and the Atomic Bomb) is a 1980 documentary film directed and produced by Jon H. Else
in association with KTEH public television in San Jose, California. The film tells the story of J. Robert Oppenheimer (1904–1967), the theoretical physicist who
led the effort to build the first atomic bomb, tested in July 1945 at Trinity site in New Mexico. Featuring candid interviews with several Manhattan Project
scientists, as well as newly declassified archival footage, "The Day After Trinity" was nominated for an Academy Award for Best Documentary Feature of 1980, and
received a Peabody Award in 1981.
</item 19>

<item 20>
Robert O'Connor (author)
Robert O'Connor (born 1959) is an American novelist, hailed as one of the most promising young American novelists and the author of a novel, "Buffalo Soldiers",
the basis for the 2001 movie of the same name.
</item 20>

<item 21>
Legends of the Fall
Legends of the Fall is a 1994 American epic historical drama film directed by Edward Zwick and starring Brad Pitt, Anthony Hopkins, Aidan Quinn, Julia Ormond
and Henry Thomas. Based on the 1979 novella of the same title by Jim Harrison, the film is about three brothers and their father living in the wilderness and
plains of Montana in the early 20th century and how their lives are affected by nature, history, war, and love. The film's time frame spans from World War I
through the Prohibition era, ending with a brief scene set in 1963. The film was nominated for three Academy Awards and won for Best Cinematography (John Toll).
Both the film and book contain occasional Cornish language terms, the Ludlows being a Cornish emigrant family.
</item 21>

<item 22>
All the King's Men (1949 film)
All the King's Men is a 1949 American film noir written, produced, and directed by Robert Rossen. It is based on the Robert Penn Warren novel of the same name.
The triple Oscar-winning production features Broderick Crawford in the role of the ambitious and sometimes ruthless politician, Willie Stark.
</item 22>

<item 23>
Len Turner
Len Turner is a former news anchor and reporter who appeared regularly on American local television stations from 1990-2008. From 2006-2008, he was an anchor
and a reporter for News 12 New Jersey, a 24-hour all news channel in the New York City metropolitan area. From 2005-2006, he was a reporter for WTXF, the Fox
Broadcasting station in Philadelphia. In 2005, he received an Emmy Award for coverage of spot news from the National Academy of Television Arts and Sciences. He
also has appeared on the following U.S. television stations: KTVI, St. Louis, WPTV-TV West Palm Beach, Florida, WEAR-TV Pensacola, Florida and WUFT-TV
Gainesville, Florida. His work has appeared on the following national networks: CNN, CNN Headline News, CNN.com, The Weather Channel, Fox News Channel, MSNBC.
His work has appeared on local broadcast stations via these feed services: CNN Newsource, NBC NewsChannel, ABC NewsOne, and Fox News Edge.
</item 23>

<item 24>
On Broadway (film)
On Broadway is an independent film, shot in Boston in May 2006, starring Joey McIntyre, Jill Flint, Eliza Dushku, Mike O'Malley, Robert Wahlberg, Amy Poehler
and Will Arnett.
</item 24>

<item 25>
Nobel Prize in Literature
The Nobel Prize in Literature (Swedish: Nobelpriset i litteratur) is a Swedish literature prize that is awarded annually, since 1901, to an author from any
country who has, in the words of the will of Swedish industrialist Alfred Nobel, produced ``in the field of literature the most outstanding work in an ideal
direction ''(original Swedish:`` den som inom litteraturen har producerat det mest framstående verket i en idealisk riktning''). Though individual works are
sometimes cited as being particularly noteworthy, the award is based on an author's body of work as a whole. The Swedish Academy decides who, if anyone, will
receive the prize. The academy announces the name of the laureate in early October. It is one of the five Nobel Prizes established by the will of Alfred Nobel
in 1895. It will not be awarded in 2018, but two names will be awarded in 2019.
</item 25>

<item 26>
Griffin Dunne
In 1995, Griffin Dunne was nominated for an Academy Award for Best Live Action Short Film for "Duke of Groove", which he directed and co-wrote. He shared the
nomination with producer Thom Colwell. Along with his producing partner, actress/producer Amy Robinson, he has produced several films including "Baby It's You",
"After Hours", "Running on Empty" and "Game 6" through their company, Double Play Productions.
</item 26>

<item 27>
Legends of the Fall
Legends of the Fall is a 1994 American epic historical drama film directed by Edward Zwick and starring Brad Pitt, Anthony Hopkins, Aidan Quinn, Julia Ormond
and Henry Thomas. Based on the 1979 novella of the same title by Jim Harrison, the film is about three brothers and their father living in the wilderness and
plains of Montana in the early 20th century and how their lives are affected by nature, history, war and love. The film's time frame spans from World War I
through the Prohibition era, ending with a brief scene set in 1963. The film was nominated for three Academy Awards and won for Best Cinematography (John Toll).
Both the film and book contain occasional Cornish language terms, the Ludlows being a Cornish emigrant family.
</item 27>

<item 28>
Tell the Truth and Run: George Seldes and the American Press
Tell the Truth and Run: George Seldes and the American Press is a 1996 documentary film about the author and critic George Seldes directed by Rick Goldsmith. It
was nominated for an Academy Award for Best Documentary Feature.
</item 28>

<item 29>
Cheryl Heuton
Cheryl Heuton is an American television writer and producer. Along with her husband and writing partner Nicolas Falacci, she co-created the television series
"Numb3rs" (2005). The couple created the show, a mathematics-centered departure from standard-fare Hollywood programming, to combat anti-intellectualism.
Falacci and Heuton were awarded the Carl Sagan Award for Public Understanding of Science in 2005 and, with "Numb3rs", the National Science Board′s Public
Service Award in 2007. Heuton and Falacci also co-wrote the TV movie "The Arrangement" (2013), an adaptation of Elmore Leonard’s story “When the Women Come Out
to Dance.”
</item 29>

<item 30>
The Big Chill (film)
The Big Chill is a 1983 American comedy - drama film directed by Lawrence Kasdan, starring Tom Berenger, Glenn Close, Jeff Goldblum, William Hurt, Kevin Kline,
Mary Kay Place, Meg Tilly, and JoBeth Williams. The plot focuses on a group of baby boomers who attended the University of Michigan, reuniting after 15 years
when their friend Alex commits suicide. Kevin Costner was cast as Alex, but all scenes showing his face were cut. It was filmed in Beaufort, South Carolina.
</item 30>

<item 31>
Robert M. Young (director)
Robert Milton Young, usually known as Robert M. Young (born November 22, 1924 in New York City, New York), is an American multi-award-winning screenwriter,
director, cinematographer and producer. In 1985 he was a member of the jury at the 14th Moscow International Film Festival. He has frequently cast Edward James
Olmos in his movies, directing him in "Alambrista!" (1977), "The Ballad of Gregorio Cortez" (1982), "Saving Grace" (1986), "Triumph of the Spirit" (1989),
"Talent for the Game" (1991), "Roosters" (1993), "Slave of Dreams" (1995) and "Caught" (1996). He produced Olmos's directorial debut, "American Me" (1992).
</item 31>

<item 32>
Night Alarm
Night Alarm is a 1934 American drama film directed by Spencer Gordon Bennet and starring Bruce Cabot as a down on his luck reporter, Hal Ashby, who tries to
make a name for himself by investigating a series of bizarre arson attacks. The film, which was a hit in movie theatres at the time, is now widely available in
the public domain.
</item 32>

<item 33>
13 Hours by Air
13 Hours by Air (also known as 20 Hours by Air) is a 1936 drama film made by Paramount Pictures and directed by Mitchell Leisen. The film stars Fred MacMurray
and Joan Bennett. The screenplay was written by Kenyon Nicholson and Bogart Rogers, based on story "Wild Wings" by Bogart Rogers and Frank Mitchell Dazey. "13
Hours by Air" was also the forerunner of the disaster film, a genre featuring a complex, heavily character-driven ensemble cast film, exploring the personal
dramas and interactions that develop among the passengers and crew as they deal with a deadly onboard emergency.
</item 33>

<item 34>
The Faithful Spy
The Faithful Spy is a novel by "New York Times" reporter Alex Berenson. The novel won an Edgar award for Best First novel. It was published in 2006 by Random
House and deals with the September 11th terrorist attacks.
</item 34>

<item 35>
Albert Brooks
Brooks also acted in other writers' and directors' films during the 1980s and 1990s. He had a cameo in the opening scene of "", playing a driver whose passenger
(Dan Aykroyd) has a shocking secret. In James L. Brooks's hit "Broadcast News" (1987), Albert Brooks was nominated for an Academy Award for Best Supporting
Actor for playing an insecure, supremely ethical network TV reporter, who offers the rhetorical question, "Wouldn't this be a great world if insecurity and
desperation made us more attractive?" He also won positive notices for his role in 1998's "Out of Sight", playing an untrustworthy banker and ex-convict.
</item 35>

<item 36>
List of accolades received by La La Land
La La Land received 14 nominations at the 89th Academy Awards tying records for most nominations by a single film with All About Eve (1950) and Titanic (1997).
It won six, Best Director (Chazelle), Best Actress (Stone), Best Cinematography (Sandgren), Best Original Score (Hurwitz), Best Original Song (``City of Stars
''), and Best Production Design (the Wascos). At the ceremony, the film was also incorrectly announced as the winner for Best Picture (which it lost to
Moonlight) after the presenters had been given the wrong envelope, and Chazelle became the youngest winner of the Best Director award. The film garnered a
leading seven Golden Globe Award nominations -- Best Motion Picture -- Musical or Comedy, Best Director, Best Actor -- Musical or Comedy for Gosling, Best
Actress -- Musical or Comedy, Best Screenplay, Best Original Score, and Best Original Song (`` City of Stars''). Winning all of its nominations, it became the
film with the most Golden Globe Awards.
</item 36>

<item 37>
Ready Player One
Ready Player One is a 2011 LitRPG science fiction novel, and the debut novel of American author Ernest Cline. The story, set in a dystopian 2040s, follows
protagonist Wade Watts on his search for an Easter egg in a worldwide virtual reality game, the discovery of which will lead him to inherit the game creator's
fortune. Cline sold the rights to publish the novel in June 2010, in a bidding war to the Crown Publishing Group (a division of Random House). The book was
published on August 16, 2011. An audiobook was released the same day; it was narrated by Wil Wheaton, who was mentioned briefly in one of the chapters. In 2012,
the book received an Alex Award from the Young Adult Library Services Association division of the American Library Association and won the 2012 Prometheus
Award.
</item 37>

<item 38>
The Big Broadcast of 1936
The Big Broadcast of 1936 is a 1935 American comedy film directed by Norman Taurog, and is the second in the series of Big Broadcast movies.
</item 38>

<item 39>
The Saint in New York (film)
The Saint in New York is an American 1938 crime film, directed by Ben Holmes and adapted from Leslie Charteris's novel of the same name by Charles Kaufman and
Mortimer Offner. After a police lieutenant is killed, the New York Police Department enlists gentleman criminal Simon Templar to fight criminal elements in the
city.
</item 39>

<item 40>
Every Secret Thing (film)
Every Secret Thing is a 2014 American crime film directed by Amy J. Berg and written by Nicole Holofcener, based on a 2004 novel of the same name written by
Laura Lippman. The film stars Diane Lane, Elizabeth Banks, Dakota Fanning, Danielle Macdonald, and Nate Parker, and is notable for being Academy Award-winning
actress Frances McDormand's debut as producer. The film was released theatrically on May 15, 2015 and on home video on August 4, 2015.
</item 40>

<item 41>
The Book of Eli
Denzel Washington as Eli Gary Oldman as Carnegie Mila Kunis as Solara Ray Stevenson as Redridge Jennifer Beals as Claudia Evan Jones as Martz Joe Pingue as Hoyt
Frances de la Tour as Martha Michael Gambon as George Tom Waits as Engineer Chris Browning as Hijack Leader Malcolm McDowell as Lombardi (uncredited)
</item 41>

<item 42>
Stephen Dunn (sound engineer)
Stephen Dunn (December 26, 1894 – February 3, 1980) was an American sound engineer. He won two Academy Awards in the category Best Sound Recording and was
nominated twice more in the same category.
</item 42>

<item 43>
BBC African Footballer of the Year
BBC African Footballer of the Year Presented by BBC World Service First awarded 1992 Currently held by Mohamed Salah Television / radio coverage Network BBC
</item 43>

<item 44>
Beginners
"Beginners" premiered at the 2010 Toronto International Film Festival, where the "Los Angeles Times" heralded it as a "heady, heartfelt film" with a cast who
have "a strong sense of responsibility to their real-world counterparts". Christopher Plummer received numerous accolades, including the 2011 Academy Award for
Best Supporting Actor, for his performance.
</item 44>

<item 45>
84th Academy Awards
The winners were announced during the awards ceremony on February 26, 2012. The Artist was the second silent feature to win Best Picture. The 1927 film Wings
was the first such film to achieve this distinction at the inaugural awards ceremony in 1929. Moreover, it was also the first black - and - white feature to win
Best Picture since 1993's Schindler's List. Best Actor winner Jean Dujardin became the first French actor to win an Oscar. With her latest win for Best Actress,
Meryl Streep became the fifth performer to win at least three acting Oscars. At age 82, Best Supporting Actor winner Christopher Plummer also made Oscar history
by becoming the oldest ever performer to win a competitive acting Oscar.
</item 45>

<item 46>
The Messenger (Zusak novel)
The Messenger is a 2002 Novel by Markus Zusak, and winner of the 2003 Children's Book Council of Australia Book of the Year Award.
</item 46>

<item 47>
9th Empire Awards
The 9th Empire Awards ceremony (officially known as the Sony Ericsson Empire Awards), presented by the British film magazine "Empire", honored the best films of
2003 and took place on 4 February 2004 at The Dorchester Hotel in London, England. During the ceremony, "Empire" presented Empire Awards in nine categories as
well as three honorary awards. The Lifetime Achievement Award was renamed to Career Achievement Award this year but was reverted to its former name at its next
and last presentation. The ceremony was televised live in the United Kingdom by Sky Movies 1 with highlights and exclusive backstage interviews airing on Sky
One Mix on 5 February. English actor Bill Bailey hosted the show for the first time. The awards were sponsored by Sony Ericsson for the second consecutive year.
</item 47>

<item 48>
Silence in Dreamland
Silence in Dreamland () is a 2013 Ecuador drama film directed by Tito Molina. It was selected as the Ecuadorian entry for the Best Foreign Language Film at the
87th Academy Awards, but was not nominated.
</item 48>

<item 49>
Prizes (novel)
Prizes is a 1995 novel written by Erich Segal. It tells stories of three principal characters: Adam Coopersmith (a genius immunologist), Sandy Raven (a cell
biologist bitter from betrayal), and Isabel Da Costa (a child prodigy who goes on to win a Nobel Prize in Physics).
</item 49>

<item 50>
70th Academy Awards
The winners were announced during the awards ceremony on March 23, 1998. With eleven awards, Titanic tied with Ben - Hur for the most academy awards in Oscar
history. It also became the first film to win Best Picture without a screenplay nomination since 1965's The Sound of Music. Best Actress winner Helen Hunt was
the first performer to win an Oscar while concurrently starring in a television series; Jack Nicholson became the fourth performer to win at least three acting
Oscars. Both won for their roles in As Good as it Gets, making it the seventh film to win both lead acting awards. Nominated for their performances as Rose
DeWitt Bukater in Titanic, Best Actress nominee Kate Winslet and Best Supporting Actress nominee Gloria Stuart became the first pair of actress nominated for
portraying the same character in the same film. At age 87, Stuart also became the oldest performer nominated for a competitive Oscar.
</item 50>
=== END ITEM id=a5b5485d3c7e92d4 ===

=== ITEM id=c18e551e8f253051 ===
Gold sentences and facts:
Sentence 0: President of the International Olympic Committee Président du Comité international olympique Olympic rings Incumbent Thomas Bach since 10 September 2013 International Olympic Committee Style His Excellency Member of IOC Executive Board Residence Lausanne Palace Seat IOC Headquarters, Lausanne, Switzerland Appointer IOC Session Elected by the IOC Members by secret ballot Term length Eight years Renewable once for four years Constituting instrument Olympic Charter Formation 1894 First holder Demetrius Vikelas Website International Olympic Committee
  Fact 0.0: The President of the International Olympic Committee is Thomas Bach.
  Fact 0.1: Thomas Bach has been President of the International Olympic Committee since 10 September 2013.
  Fact 0.2: The President of the International Olympic Committee is styled His Excellency.
  Fact 0.3: The President of the International Olympic Committee is a Member of the IOC Executive Board.
  Fact 0.4: The President of the International Olympic Committee resides at Lausanne Palace.
  Fact 0.5: The seat of the International Olympic Committee is IOC Headquarters in Lausanne, Switzerland.
  Fact 0.6: The appointer of the President is the IOC Session.
  Fact 0.7: The President is elected by the IOC Members by secret ballot.
  Fact 0.8: The term length of the President is eight years.
  Fact 0.9: The President's term is renewable once for four years.
  Fact 0.10: The constituting instrument of the office is the Olympic Charter.
  Fact 0.11: The office was formed in 1894.
  Fact 0.12: The first holder of the office was Demetrius Vikelas.
  Fact 0.13: The office's website is the International Olympic Committee website.
Sentence 1: Julio César Maglione (born November 14, 1935 in Montevideo, Uruguay) is a member of the International Olympic Committee (IOC) from Uruguay. He has been an IOC member since 1996.
  Fact 1.0: Julio César Maglione was born on November 14, 1935 in Montevideo, Uruguay.
  Fact 1.1: Julio César Maglione is a member of the International Olympic Committee.
  Fact 1.2: Julio César Maglione is from Uruguay.
  Fact 1.3: Julio César Maglione has been an IOC member since 1996.

Retrieved items:
<item 1>
Julio Terrazas Sandoval
Julio Terrazas Sandoval (March 7, 1936 – December 9, 2015) was a Cardinal Priest and Archbishop Emeritus of the Roman Catholic Archdiocese of Santa Cruz de la
Sierra in the Roman Catholic Church.
</item 1>

<item 2>
Julio Maglione
Julio César Maglione (born November 14, 1935 in Montevideo, Uruguay) is a member of the International Olympic Committee (IOC) from Uruguay. He has been an IOC
member since 1996.
</item 2>

<item 3>
Julio César Vásquez
Julio César Vásquez (born July 13, 1965 in Santa Fe, Argentina) is an Argentine retired professional boxer best known to have held a WBA junior middleweight
title.
</item 3>

<item 4>
Julio Valle Castillo
Julio Valle Castillo (born August 10, 1952), was born in Masaya, Nicaragua. He is a poet, novelist, painter, essayist, and a critic of literature and art.
</item 4>

<item 5>
Julio César Félix
Julio César Félix (born January 10, 1988 in Mexico City, Distrito Federal, Mexico) is a Mexican professional boxer in the Minimumweight division.
</item 5>

<item 6>
Julio Castellanos
Julio Castellanos González (b. Mexico City, October 3, 1905 – d. Mexico City, July 16, 1947) was a Mexican painter and engraver.
</item 6>

<item 7>
Julio César Benítez
Julio César Benítez Amodeo (October 1, 1940 – April 6, 1968) was an Uruguayan footballer, known for his time in FC Barcelona from 1961 until his surprising
death in 1968.
</item 7>

<item 8>
Jeffrey Peterson
Philippines Society, a Washington, D.C. based private sector initiative chaired by U.S. Ambassador John Negroponte and former AIG Chairman Maurice "Hank"
Greenberg. A prominent picture of Peterson with Benigno Aquino III, former President of the Philippines, was set at the Malacañang Palace and featured in a 2017
print publication.According to Maricopa County's property records, Peterson owned a residence in the same condominium as Arizona Senator John McCain.
</item 8>

<item 9>
Juan Mayr
Juan Mayr Maldonado (born 27 May 1952) is a Colombian photographer and environmentalist currently serving as Ambassador of Colombia to Germany. From 1993 to
1996, Mayr was elected Vice President of the World Conservation Union. In 1998 he became Minister of Environment of Colombia. He has also been president of the
United Nations' conference on Biosafety.
</item 9>

<item 10>
Teodoro Buontempo
Born in Carunchio, Chieti, graduated in accounting, Buontempo started the first political experiences in Ortona, then, in 1968, he moved to Rome where he
founded one of the first free Italian radios, "Radio Alternativa", whose headquarters in Via Sommacampagna became the focus of dozens of initiatives by the
young members of the MSI-DN party. Member of the Central Committee of the MSI-DN from the 70s, in 1981 he was elected city councilor of Rome, and promptly
re-elected until 1997. He was also member of the Italian parliament from 1992 al 2006, at first with MSI-DN, later with Alleanza Nazionale. In 2007 he came out
from the party due to disagreements with the secretary Gianfranco Fini and joined the movement La Destra in which he had the role of president until his death.
From 2010 until his death he was also assessor to the House of the Lazio Regional government under the Renata Polverini presidency.
</item 10>
=== END ITEM id=c18e551e8f253051 ===
