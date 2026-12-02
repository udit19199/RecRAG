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

=== ITEM id=af07c7ab1945716e ===
Gold sentences and facts:
Sentence 0: The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.
  Fact 0.0: The Shins are an American indie rock band.
  Fact 0.1: The Shins are from Albuquerque, New Mexico.
  Fact 0.2: The Shins were formed in 1996.
Sentence 1: Paramore is an American rock band from Franklin, Tennessee, formed in 2004.
  Fact 1.0: Paramore is an American rock band.
  Fact 1.1: Paramore is from Franklin, Tennessee.
  Fact 1.2: Paramore was formed in 2004.

Retrieved items:
<item 1>
The Preytells
The Preytells were an Australian indie rock band from Perth, formed in 2004 by Jessica Bennett (a.k.a. Audrey Tell) on lead guitar and backing vocals, Simon
Okely (a.k.a. Will Tell) on guitar and lead vocals, Jaclyn Pearson on drums and percussion and Cameron Stewart on bass guitar and backing vocals.

 Their sole album, "Flood Songs/June Songs", was issued in September 2009; before they disbanded later that year.

 Their single, "Shout!"

 ( May 2008), was nominated for WAM Song of the Year in the Pop category in 2008; while, "Lord Hold My Hand", was nominated for the same category in 2009.
</item 1>

<item 2>
Souther–Hillman–Furay Band
The Souther Hillman Furay Band (SHF) was a country rock supergroup led by singer-songwriters Richie Furay (Buffalo Springfield, Poco), Chris Hillman (The Byrds,
The Flying Burrito Brothers, Manassas), and J.D. Souther (Longbranch Pennywhistle, noted songwriter for Linda Ronstadt and the Eagles).

 The band recorded two albums during the 1970s before breaking up due to disagreements between the members.
</item 2>

<item 3>
The Shins
The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.

 The band's current lineup consists of James Mercer (vocals, guitar, songwriter), Jon Sortland (drums), Mark Watrous (guitar), Casey Foubert (guitar), Yuuki
Matthews (bass), and Patti King (keyboards).

 The band is based in Portland, Oregon.
</item 3>

<item 4>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 4>

<item 5>
Grow Up (Paramore song)
"Grow Up" is a song by American rock band Paramore, and is the third track from their self-titled fourth studio album "Paramore".

 Despite not being released as a single, the song charted at #36 on the UK Rock chart.

 It garnered acclaim from music critics, who called the song one of the standout tracks on "Paramore", and praised its production and lyricism.
</item 5>

<item 6>
RPA &amp; The United Nations of Sound
The band played in Australia also during the Splendour in the Grass Festival in late July.

 The band's debut album as Richard's backing lineup, entitled "United Nations of Sound", was released on 19 July 2010.

 "Born Again", the first proper single, was officially released the same day of the album as a digital download.
</item 6>

<item 7>
Stay the Night (Zedd song)
"Stay the Night" is a song by Russian-German electronic dance music producer Zedd, from the deluxe edition (2013) of his debut studio album, "Clarity " (2012).

 It features vocals from Hayley Williams, the lead singer of American rock group Paramore.

 The song was written by Zedd, Williams, Benjamin Eli Hanna, and Carah Faye.

 "Stay the Night" was released to digital retailers on September 10, 2013, by Interscope Records as the lead single off the deluxe edition of "Clarity", and the
fourth overall single from the album.
</item 7>

<item 8>
Singles Club (EP)
Singles Club is an EP released by American rock band Paramore.

 The songs were released as promotional singles between October and December 2011, culminating in the release of a box set containing the three constituent
songs plus "Monster", which was recorded during the same sessions.

 The EP and box set were released on December 14, 2011 on Paramore's website.

 The EP is the first release of new material by Paramore not to include band members Josh and Zac Farro.
</item 8>

<item 9>
List of the Smashing Pumpkins band members
The Smashing Pumpkins are an alternative rock band formed in Chicago, Illinois in 1988.

 The band was formed by guitarist/vocalist Billy Corgan and guitarist James Iha after the demise of Corgan's first band, The Marked.

 Since its inception, The Smashing Pumpkins has gone through multiple line-up changes, with Corgan the only consistent member.
</item 9>

<item 10>
Hayley Williams
Hayley Nichole Williams (born December 27, 1988) is an American singer, songwriter and musician.

 She serves as the lead vocalist, primary songwriter and occasional keyboardist of the rock band Paramore.

 The band was formed in 2004 by Josh Farro, Zac Farro, Jeremy Davis and Williams.

 The band consists of Hayley Williams, Zac Farro and Taylor York.

 The band has five studio albums: "All We Know Is Falling" (2005), "Riot!

" (2007), "Brand New Eyes" (2009), "Paramore" (2013) and "After Laughter" (2017).
</item 10>

<item 11>
Zac Farro
Zachary Wayne "Zac" Farro (born June 4, 1990) is an American musician and drummer of the rock band Paramore.

 He is also the younger brother of Josh Farro, who is Paramore's former lead guitarist and backing vocalist.

 After he and his brother exited Paramore in 2010, Josh formed a band named Novel American, which Zac was also a part of.

 Zac is currently the sole member of the band HalfNoise.

 Farro rejoined Paramore on February 2, 2017.
</item 11>

<item 12>
Shela (Japanese singer)
Shela (シェラ ) is a Japanese Pop singer and actress made a debut under avex trax label.

 Before her career started, shela was the lead vocalist and saxophonist of the three member band FBI from 1997 to 1998.

 In 1999 she signed with avex trax, and embarked on a solo career.

 In 2004 she joined the band, sunny-side up, and split with the original line-up in 2005.

 As of 2009 shela has made her comeback currently signed to the indie label Rosso Records.
</item 12>

<item 13>
Paramore (album)
Paramore is the self-titled fourth studio album by American rock band Paramore.

 It was released on April 5, 2013, through Fueled by Ramen as a follow-up to "Brand New Eyes" (2009).

 It is their first full-length album released after the departure of co-founders Josh and Zac Farro in 2010.

 Recorded between April and November 1, 2012, the album was described by the band as being a "statement" and a reintroduction of the band to the world and to
themselves.

 It is the only album without Zac Farro on drums, and the final album recorded with bassist Jeremy Davis before he left the band in 2015.
</item 13>

<item 14>
List of songs recorded by Paramore
American rock band Paramore have recorded songs for five studio albums, a box set, an extended play and two soundtrack albums.

 In 2002, at age 13, vocalist Hayley Williams moved to Franklin, Tennessee, where she met brothers Josh Farro and Zac Farro.

 The band was officially formed by Josh Farro (lead guitar and backing vocals), Zac Farro (drums), Jeremy Davis (bass guitar) and Williams (lead vocals) in
2004, with the later addition of Williams' neighbor Jason Bynum (rhythm guitar).

 In 2005, Paramore signed with the New York City-based Fueled by Ramen and released their debut album entitled "All We Know Is Falling" that year.

 Three singles were released to promote the album.
</item 14>

<item 15>
Edward Sharpe and the Magnetic Zeros
Edward Sharpe and the Magnetic Zeros is an American folk rock band formed in Los Angeles, California in 2007.

 The group is led by lead singer Alex Ebert.

 The band's name is based on a story Ebert wrote in his youth, about a messianic figure named Edward Sharpe.

 Drawing from roots rock, folk, gospel, and psychedelic music, the band's image and sound evoke the hippie movement of the 1960s and 1970s.

 The group's first show was played July 18, 2007 at The Troubadour in West Hollywood, California.

 Their first studio album, "Up from Below", was released on July 7, 2009 on Community Records and featured the popular single "Home".

 The group released their second full-length album, "Here", on May 29, 2012, and third album, "Edward Sharpe and the Magnetic Zeros", on July 23, 2013.

 Their fourth studio album, "PersonA", was released in April 2016.
</item 15>

<item 16>
Paramore discography
The American rock band Paramore has released five studio albums, three extended plays, two live albums, eighteen singles, one video album, and nineteen music
videos.

 The band was formed in Franklin, Tennessee, in 2004 by lead vocalist Hayley Williams with guitarists Josh Farro and Taylor York, bassist Jeremy Davis, and
drummer Zac Farro.

 In 2005, Paramore signed with the New York City-based Fueled by Ramen and released their debut album entitled "All We Know Is Falling".

 Three singles were released from the album, but none of them charted.

 The album did not chart in the "Billboard" 200 either, although it peaked at number thirty in the "Billboard" Top Heatseekers.

 "All We Know Is Falling" received Gold certification in the United Kingdom and in July 2014 the RIAA certified the album Gold in the United States.
</item 16>

<item 17>
Paramore
Paramore is an American rock band from Franklin, Tennessee, formed in 2004.

 The band currently consists of lead vocalist Hayley Williams, guitarist Taylor York and drummer Zac Farro.
</item 17>

<item 18>
The Only Exception
"The Only Exception" is a song by American rock band Paramore.

 It was released by Fueled by Ramen in February 2010 as the third single from the band's third studio album, "Brand New Eyes" (2009).

 The song was written by band members Hayley Williams and Josh Farro; Paramore is also credited as being co-producers to the song.

 The song was generally well received by music critics; praise of the song was mainly about Williams' vocal performance.

 Music critics reviewing the song noted that "The Only Exception" was a different musical theme for the band.
</item 18>

<item 19>
After Laughter
After Laughter is the fifth studio album by American rock band Paramore.

 It was released on May 12, 2017, through Fueled by Ramen as a follow-up to "Paramore", their 2013 self-titled album.

 The album was produced by guitarist Taylor York alongside previous collaborator, Justin Meldal-Johnsen.

 It is the band's first album since the return of drummer Zac Farro, who left the band with his brother Josh in 2010, and the departure of former bassist Jeremy
Davis, who left the band in 2015.

 "After Laughter" represents a complete departure from the usual pop punk and alternative rock sound of their previous releases.

 The album touches on themes of exhaustion, depression and anxiety, contrasting the upbeat and vibrant sound of the record.
</item 19>

<item 20>
Hate to See Your Heart Break
"Hate to See Your Heart Break" is a song by American rock band Paramore, recorded for their 2013 self-titled fourth album "Paramore".

 It was re-recorded to feature vocals by Joy Williams (formerly of The Civil Wars) for the 2014 deluxe edition of the album, the first time Paramore has
collaborated with another artist or group on a studio recording.
</item 20>
=== END ITEM id=af07c7ab1945716e ===

=== ITEM id=c81fcfc2b311d311 ===
Gold sentences and facts:
Sentence 0: Donald Trump is the 45th and current president , inaugurated on January 20 , 2017 .
  Fact 0.0: Donald Trump is the 45th president.
  Fact 0.1: Donald Trump is the current president.
  Fact 0.2: Donald Trump was inaugurated on January 20, 2017.
Sentence 1: President of the United States of America Presidential Seal Presidential Standard Incumbent Donald Trump since January 20 , 2017 Executive Branch of the U.S. Government Executive Office of the President Style Mr. President ( informal ) The Honorable ( formal ) His Excellency ( international correspondence ) Status Head of State Head of Government Member of Cabinet Domestic Policy Council National Economic Council National Security Council Residence White House Seat Washington , D.C. Appointer Electoral College of the United States Term length Four years , renewable once ( Amendment XXII ) Constituting instrument United States Constitution Inaugural holder George Washington Formation March 4 , 1789 ( 229 years ago ) ( 1789 - 03 - 04 ) Salary $400,000 annually Website whitehouse.gov
  Fact 1.0: The office of President of the United States of America is part of the Executive Branch of the U.S. Government.
  Fact 1.1: The incumbent is Donald Trump, since January 20, 2017.
  Fact 1.2: The office is part of the Executive Office of the President.
  Fact 1.3: The style of address is 'Mr. President' (informal), 'The Honorable' (formal), and 'His Excellency' (international correspondence).
  Fact 1.4: The office has the status of Head of State and Head of Government.
  Fact 1.5: The office is a member of the Cabinet, the Domestic Policy Council, the National Economic Council, and the National Security Council.
  Fact 1.6: The official residence is the White House.
  Fact 1.7: The seat is Washington, D.C.
  Fact 1.8: The appointer is the Electoral College of the United States.
  Fact 1.9: The term length is four years, renewable once (Amendment XXII).
  Fact 1.10: The constituting instrument is the United States Constitution.
  Fact 1.11: The inaugural holder is George Washington.
  Fact 1.12: The office was formed on March 4, 1789, which the page describes as 229 years ago.
  Fact 1.13: The salary is $400,000 annually.
  Fact 1.14: The official website is whitehouse.gov.

Retrieved items:
<item 1>
President of the United States
Kennedy ( 1961 -- 1963 ) Lyndon B. Johnson ( 1963 -- 1969 ) Richard Nixon ( 1969 -- 1974 ) Gerald Ford ( 1974 -- 1977 ) Jimmy Carter ( 1977 -- 1981 ) Ronald
Reagan ( 1981 -- 1989 ) George H.W. Bush ( 1989 -- 1993 ) Bill Clinton ( 1993 -- 2001 ) George W. Bush ( 2001 -- 2009 ) Barack Obama ( 2009 -- 2017 ) Donald
Trump ( 2017 -- present ) Presidency timelines Wilson Harding Coolidge Hoover F.D. Roosevelt Truman Eisenhower Kennedy L.B. Johnson Nixon Ford Carter Reagan
G.H.W. Bush Clinton G.W. Bush Obama Trump Book Category Chief executives of the United States Federal President of the United States State governors ( current
list ) Alabama Alaska Arizona Arkansas California list Colorado Connecticut Delaware Florida Georgia Hawaii list Idaho Illinois list Indiana list Iowa list
Kansas Kentucky list Louisiana Maine list Maryland list Massachusetts Michigan list Minnesota list Mississippi Missouri Montana Nebraska list Nevada New
Hampshire list New Jersey list New Mexico list New York list North Carolina list North Dakota list Ohio Oklahoma list Oregon
</item 1>

<item 2>
President of the United States
Book Category Portal Heads of state and government of North America Heads of state Sovereign states Antigua and Barbuda Bahamas Barbados Belize Canada Costa
Rica Cuba Dominica Dominican Republic El Salvador Grenada Guatemala Haiti Honduras Jamaica Mexico Nicaragua Panama Saint Kitts and Nevis Saint Lucia Saint
Vincent and the Grenadines Trinidad and Tobago United States Heads of government Sovereign states Antigua and Barbuda Bahamas Barbados Belize Canada Costa Rica
Cuba Dominica Dominican Republic El Salvador Grenada Guatemala Haiti Honduras Jamaica Mexico Nicaragua Panama Saint Kitts and Nevis Saint Lucia Saint Vincent
and the Grenadines Trinidad and Tobago United States VIAF : 123879793 LCCN : n80001199 ISNI : 0000 0001 2106 1812 GND : 2033432 - 1 SUDOC : 026377519 BNF :
cb11863688j ( data ) Retrieved from `` https://en.wikipedia.org/w/index.php?title=President_of_the_United_States&oldid=837764569 '' Categories : Presidents of
the United States Presidency of the United States United States presidential history 1789 establishments in the United States Hidden categories : CS1 : Julian
-- Gregorian uncertainty
</item 2>

<item 3>
President of the United States
President of the United States - wikipedia President of the United States Jump to : navigation , search `` POTUS '' redirects here . For the political talk
radio channel , see P.O.T.U.S. ( Sirius XM ) . For other uses , see President of the United States ( disambiguation ) . For a list , see List of Presidents of
the United States . President of the United States of America Presidential Seal Presidential Standard Incumbent Donald Trump since January 20 , 2017 Executive
Branch of the U.S. Government Executive Office of the President Style Mr. President ( informal ) The Honorable ( formal ) His Excellency ( international
correspondence ) Status Head of State Head of Government Member of Cabinet Domestic Policy Council National Economic Council National Security Council Residence
White House Seat Washington , D.C. Appointer Electoral College of the United States Term length Four years , renewable once ( Amendment XXII ) Constituting
instrument United States Constitution Inaugural holder George Washington Formation March 4 , 1789 ( 229 years ago ) ( 1789 - 03 - 04 ) Salary $400,000 annually
Website whitehouse.gov This article is part of a series on the Politics of the United
</item 3>

<item 4>
Vice President of the United States
Roles of the vice president ( edit ) This article is part of a series on the Politics of the United States of America Federal Government ( show ) Constitution
of the United States Law Taxation Legislature ( show ) United States Congress House of Representatives Speaker Paul Ryan ( R ) Majority Leader Kevin McCarthy (
R ) Minority Leader Nancy Pelosi ( D ) Congressional districts United States Senate President Mike Pence ( R ) President Pro Tempore Orrin Hatch ( R ) President
Pro Tempore Emeritus Patrick Leahy ( D ) Majority Leader Mitch McConnell ( R ) Minority Leader Chuck Schumer ( D ) Executive ( show ) President of the United
States Donald Trump ( R ) Vice President of the United States Mike Pence ( R ) Cabinet Federal agencies Executive Office Judiciary ( show ) Supreme Court of the
United States Chief Justice John Roberts Kennedy Thomas Ginsburg Breyer Alito Sotomayor Kagan Gorsuch Courts of Appeals District Courts ( list ) Other tribunals
Elections ( show ) Presidential elections Midterm elections Off - year elections Political parties ( show ) Democratic Republican Third parties Federalism (
show ) State Government Governors Legislatures ( List ) State courts Local government Other countries Atlas This section needs additional citations for
verification .
</item 4>

<item 5>
Vice President of the United States
Vice president of the United States - wikipedia Vice president of the United States Jump to : navigation , search For a list of office - holders , see List of
Vice Presidents of the United States . Vice President of the United States of America Vice Presidential seal Vice Presidential standard Incumbent Mike Pence
since January 20 , 2017 Executive branch of the U.S. government Office of the Vice President Style Mr. Vice President ( Informal ) The Honorable ( Formal ) Mr.
President ( When presiding over Senate ) His Excellency ( In international correspondence ) Member of Cabinet National Security Council President of the U.S.
Senate Residence Number One Observatory Circle Seat Washington , D.C. Appointer Electoral College Term length 4 years Constituting instrument U.S.
</item 5>

<item 6>
President of the United States
Hayes ( 1877 -- 1881 ) James A. Garfield ( 1881 ) Chester A. Arthur ( 1881 -- 1885 ) Grover Cleveland ( 1885 -- 1889 ) Benjamin Harrison ( 1889 -- 1893 ) Grover
Cleveland ( 1893 -- 1897 ) William McKinley ( 1897 -- 1901 ) Theodore Roosevelt ( 1901 -- 1909 ) William H. Taft ( 1909 -- 1913 ) Woodrow Wilson ( 1913 -- 1921
) Warren G. Harding ( 1921 -- 1923 ) Calvin Coolidge ( 1923 -- 1929 ) Herbert Hoover ( 1929 -- 1933 ) Franklin D. Roosevelt ( 1933 -- 1945 ) Harry S. Truman (
1945 -- 1953 ) Dwight D. Eisenhower ( 1953 -- 1961 ) John F. Kennedy ( 1961 -- 1963 ) Lyndon B.
</item 6>

<item 7>
President of the United States
It also prohibits a person from being elected to the presidency more than once if that person previously had served as president , or acting president , for
more than two years of another person 's term as president . In all , 44 individuals have served 45 presidencies ( counting Grover Cleveland 's two
non-consecutive terms separately ) spanning 57 full four - year terms . Donald Trump is the 45th and current president , inaugurated on January 20 , 2017 .
Contents ( hide ) 1 Origin 2 Powers and duties 2.1 Article I legislative role 2.2 Article II executive powers 2.2. 1 War and foreign affairs powers 2.2. 2
Administrative powers 2.2. 3 Juridical powers 2.2.
</item 7>

<item 8>
President of the United States
Images of documents written by U.S. presidents Presidents of the United States ( list ) George Washington ( 1789 -- 1797 ) John Adams ( 1797 -- 1801 ) Thomas
Jefferson ( 1801 -- 1809 ) James Madison ( 1809 -- 1817 ) James Monroe ( 1817 -- 1825 ) John Quincy Adams ( 1825 -- 1829 ) Andrew Jackson ( 1829 -- 1837 )
Martin Van Buren ( 1837 -- 1841 ) William Henry Harrison ( 1841 ) John Tyler ( 1841 -- 1845 ) James K. Polk ( 1845 -- 1849 ) Zachary Taylor ( 1849 -- 1850 )
Millard Fillmore ( 1850 -- 1853 ) Franklin Pierce ( 1853 -- 1857 ) James Buchanan ( 1857 -- 1861 ) Abraham Lincoln ( 1861 -- 1865 ) Andrew Johnson ( 1865 --
1869 ) Ulysses S. Grant ( 1869 -- 1877 ) Rutherford B. Hayes ( 1877 -- 1881 ) James A.
</item 8>

<item 9>
President of the United States
Świątczak , Wasilewska , Iwona . `` The Toughest Season in the White House '' : The Rhetorical Presidency and the State of the Union Address , 1953 -- 1992 .
PhD thesis . University of Helsinki , 2014 . ISBN 978 - 951 - 51 - 0248 - 5 . Primary sources Waldman , Michael -- Stephanopoulos , George . My Fellow Americans
: The Most Important Speeches of America 's presidents , from George Washington to George W. Bush . Sourcebooks Trade . 2003 . ISBN 1 - 4022 - 0027 - 7 Jacobs ,
Ron . Interview with Joseph G. Peschek and William Grover , authors of The Unsustainable Presidency , a book offering an analysis of the role the US President
plays in economics and politics External links Wikisource has original text related to this article : President of the United States Wikimedia Commons has media
related to Presidents of the United States . Wikiquote has quotations related to : President of the United States Official `` Executive Office of the President
'' . Retrieved January 21 , 2009 .
</item 9>

<item 10>
President of the United States
Jump up ^ The informal term POTUS originated in the Phillips Code , a shorthand method created in 1879 by Walter P. Phillips for the rapid transmission of press
reports by telegraph . Jump up ^ The nine vice presidents who succeeded to the presidency upon their predecessor 's death or resignation and finished - out that
unexpired term are John Tyler ( 1841 ) ; Millard Fillmore ( 1850 ) ; Andrew Johnson ( 1865 ) ; Chester A. Arthur ( 1881 ) ; Theodore Roosevelt ( 1901 ) ; Calvin
Coolidge ( 1923 ) ; Harry S. Truman ( 1945 ) ; Lyndon B. Johnson ( 1963 ) ; and Gerald Ford ( 1974 ) . Jump up ^ Foreign - born American citizens who met the
age and residency requirements at the time the Constitution was adopted were also eligible for the presidency . However , this allowance has since become
obsolete . References Jump up ^ `` How To Address The President ; He Is Not Your Excellency Or Your Honor , But Mr. President '' . The New York Times . August 2
, 1891 .
</item 10>

<item 11>
President of the United States
district federal enclaves Indian reservations insular zones minor outlying islands populated places states Earthquakes Extreme points Islands Mountains peaks
ranges Appalachian Rocky National Park Service National Parks Regions East Coast West Coast Great Plains Gulf Mid-Atlantic Midwestern New England Pacific
Central Eastern Northern Northeastern Northwestern Southern Southeastern Southwestern Western Rivers Colorado Columbia Mississippi Missouri Ohio Rio Grande
Yukon Time Water supply and sanitation Politics Federal Executive Cabinet Civil service Executive departments Executive Office Independent agencies Law
enforcement President of the United States Public policy Legislative House of Representatives current members Speaker Senate current members President pro
tempore Vice President Judicial Courts of appeals District courts Supreme Court Law Bill of Rights civil liberties Code of Federal Regulations Constitution
federalism preemption separation of powers Federal Reporter United States Code United States Reports Intelligence Central Intelligence Agency Defense
Intelligence Agency Federal Bureau of Investigation National Geospatial - Intelligence Agency National Reconnaissance Office National Security Agency Office of
the Director of National Intelligence Uniformed Armed Forces Army Marine Corps Navy Air Force Coast Guard National Guard NOAA Corps Public Health Service Corps
51st state political status of Puerto Rico District of Columbia statehood movement Elections Electoral College Foreign relations Foreign policy Hawaiian
sovereignty movement Ideologies anti-Americanism exceptionalism nationalism Local government Parties Democratic Republican Third parties Red states and blue
states Purple America Scandals
</item 11>

<item 12>
President of the United States
In the 20th century , critics charged that too many legislative and budgetary powers that should have belonged to Congress had slid into the hands of presidents
. As the head of the executive branch , presidents control a vast array of agencies that can issue regulations with little oversight from Congress . One critic
charged that presidents could appoint a `` virtual army of ' czars ' -- each wholly unaccountable to Congress yet tasked with spearheading major policy efforts
for the White House '' . Presidents have been criticized for making signing statements when signing congressional legislation about how they understand a bill
or plan to execute it . This practice has been criticized by the American Bar Association as unconstitutional . Conservative commentator George Will wrote of an
`` increasingly swollen executive branch '' and `` the eclipse of Congress '' . According to Article II , Section 3 of the Constitution , the president may
convene either or both houses of Congress . If both houses can not agree on a date of adjournment , the president may appoint a date for Congress to adjourn .
</item 12>

<item 13>
President of the United States
Administrative powers Suffice it to say that the President is made the sole repository of the executive powers of the United States , and the powers entrusted
to him as well as the duties imposed upon him are awesome indeed . William Rehnquist , Nixon v. General Services Administration , 433 U.S. 425 ( 1977 ) (
dissenting opinion ) The president is the head of the executive branch of the federal government and is constitutionally obligated to `` take care that the laws
be faithfully executed '' . The executive branch has over four million employees , including members of the military . Presidents make numerous executive branch
appointments : an incoming president may make up to 6,000 before taking office and 8,000 more while serving . Ambassadors , members of the Cabinet , and other
federal officers , are all appointed by a president with the `` advice and consent '' of a majority of the Senate . When the Senate is in recess for at least
ten days , the president may make recess appointments . Recess appointments are temporary and expire at the end of the next session of the Senate . The power of
a president to fire executive officials has long been a contentious political issue .
</item 13>

<item 14>
President of the United States
Jump up ^ `` Obama signs protection bill for former presidents '' . The Washington Times . January 10 , 2013 . Retrieved August 14 , 2013 . Jump up ^ `` Shock
and Anger Flash Throughout the United States '' . Associated Press . March 31 , 1981 . Retrieved March 11 , 2011 . Jump up ^ `` Four Presidents '' . Reagan
Presidential Library , National Archives and Records Administration . Retrieved April 3 , 2011 . Jump up ^ `` Biography of Richard M. Nixon '' .
obamawhitehouse.archives.gov . , The White House . Jump up ^ 44 U.S.C. § 2112 Further reading Balogh , Brian and Bruce J. Schulman , eds . Recapturing the Oval
Office : New Historical Approaches to the American Presidency ( Cornell University Press , 2015 ) , 311 pp . Bumiller , Elisabeth ( January 2009 ) . `` Inside
the Presidency '' . National Geographic . 215 ( 1 ) : 130 -- 149 . Couch , Ernie .
</item 14>

<item 15>
President of the United States
The president is further empowered to grant federal pardons and reprieves , and to convene and adjourn either or both houses of Congress under extraordinary
circumstances . The president directs the foreign and domestic policies of the United States , and takes an active role in promoting his policy priorities to
members of Congress . In addition , as part of the system of checks and balances , Article One of the United States Constitution gives the president the power
to sign or veto federal legislation . Since the office of president was established in 1789 , its power has grown substantially , as has the power of the
federal government as a whole . Through the Electoral College , the registered voters indirectly elect the president and vice president to a four - year term .
This is the only federal election in the United States which is not decided by popular vote . Nine vice presidents became president by virtue of a president 's
intra-term death or resignation . The Twenty - second Amendment precludes any United States citizen from being elected president for a third term .
</item 15>

<item 16>
President of the United States
The President of the United States ( POTUS / ˈpoʊtəs / POH - təs ) is the head of state and head of government of the United States of America . The president
directs the executive branch of the federal government and is the commander - in - chief of the United States Armed Forces . In contemporary times , the
president is looked upon as the world 's most powerful political figure and as the leader of the only current global superpower . The role includes
responsibility for the world 's most expensive military that has the second largest nuclear arsenal . The president also leads the nation with the largest
economy by nominal GDP . The president possesses significant domestic and international hard and soft power . Article II of the Constitution establishes the
executive branch of the federal government . It vests the executive power of the United States in the president . The power includes the execution and
enforcement of federal law , alongside the responsibility of appointing federal executive , diplomatic , regulatory and judicial officers , and concluding
treaties with foreign powers with the advice and consent of the Senate .
</item 16>

<item 17>
President of the United States
The modern presidency holds the president as one of the nation 's premier celebrities . Some argue that images of the presidency have a tendency to be
manipulated by administration public relations officials as well as by presidents themselves . One critic described the presidency as `` propagandized
leadership '' which has a `` mesmerizing power surrounding the office '' . Administration public relations managers staged carefully crafted photo - ops of
smiling presidents with smiling crowds for television cameras . One critic wrote the image of John F. Kennedy was described as carefully framed `` in rich
detail '' which `` drew on the power of myth '' regarding the incident of PT 109 and wrote that Kennedy understood how to use images to further his presidential
ambitions . As a result , some political commentators have opined that American voters have unrealistic expectations of presidents : voters expect a president
to `` drive the economy , vanquish enemies , lead the free world , comfort tornado victims , heal the national soul and protect borrowers from hidden credit -
card fees '' .
</item 17>

<item 18>
President of the United States
= Air Force CG = Coast Guard United States articles History By event Timeline of U.S. history Pre-Columbian era Colonial era Thirteen Colonies military history
Continental Congress American Revolution War American frontier Confederation Period Drafting and ratification of Constitution Federalist Era War of 1812
Territorial acquisitions Territorial evolution Mexican -- American War Civil War Reconstruction Era Indian Wars Gilded Age Progressive Era African - American
civil rights movement 1865 -- 1896 / 1896 -- 1954 / 1954 -- 1968 Spanish -- American War Imperialism World War I Roaring Twenties Great Depression World War II
home front Nazism in the United States American Century Cold War Korean War Space Race Feminist Movement Vietnam War Post-Cold War ( 1991 -- 2008 ) War on
Terror War in Afghanistan Iraq War Recent events ( 2008 -- present ) By topic Outline of U.S. history Demographic Discoveries Economic debt ceiling Inventions
before 1890 1890 -- 1945 1946 -- 91 after 1991 Military Postal Technological and industrial Geography Territory counties federal district federal enclaves
Indian reservations insular zones minor outlying islands populated places states Earthquakes
</item 18>

<item 19>
President of the United States
Before executing the powers of the office , a president is constitutionally required to take the presidential oath : I do solemnly swear ( or affirm ) that I
will faithfully execute the Office of President of the United States , and will to the best of my Ability , preserve , protect , and defend the Constitution of
the United States . Presidents have traditionally palmed a Bible while taking the oath and have added , `` So help me God ! '' to the end of the oath . Although
the oath may be administered by any person authorized by law to administer oaths , presidents are traditionally sworn in by the Chief Justice of the United
States , except when vice presidents have succeeded to the presidency due to a president 's death or resignation . Tenure and term limits Franklin D. Roosevelt
was elected to four terms as President of the United States . Since ratification of the Twenty - second Amendment in 1951 , no one can be elected president more
than twice . The term of office for the president is four years . As the first president , George Washington set an unofficial precedent by serving only two
terms .
</item 19>

<item 20>
President of the United States
000 annually Website whitehouse.gov This article is part of a series on the Politics of the United States of America Federal Government ( show ) Constitution of
the United States Law Taxation Legislature ( show ) United States Congress House of Representatives Speaker Paul Ryan ( R ) Majority Leader Kevin McCarthy ( R )
Minority Leader Nancy Pelosi ( D ) Congressional districts United States Senate President Mike Pence ( R ) President Pro Tempore Orrin Hatch ( R ) President Pro
Tempore Emeritus Patrick Leahy ( D ) Majority Leader Mitch McConnell ( R ) Minority Leader Chuck Schumer ( D ) Executive ( show ) President of the United States
Donald Trump ( R ) Vice President of the United States Mike Pence ( R ) Cabinet Federal agencies Executive Office Judiciary ( show ) Supreme Court of the United
States Chief Justice John Roberts Kennedy Thomas Ginsburg Breyer Alito Sotomayor Kagan Gorsuch Courts of Appeals District Courts ( list ) Other tribunals
Elections ( show ) Presidential elections Midterm elections Off - year elections Political parties ( show ) Democratic Republican Third parties Federalism (
show ) State Government Governors Legislatures ( List ) State courts Local government Other countries Atlas The President of the United States ( POTUS / ˈpoʊtəs
/
</item 20>
=== END ITEM id=c81fcfc2b311d311 ===

=== ITEM id=1f71d00a931462c8 ===
Gold sentences and facts:
Sentence 0: A third series was confirmed to be in production by writer Simon Nye at the BFI and Radio Times Television Festival on 8 April 2017 . He described the third series as having `` some exotic new animals '' , and that production would begin in three weeks ' time , upon Keeley Hawes 's arrival in Corfu for filming . It will be set in 1937 .
  Fact 0.0: A third series was confirmed to be in production by writer Simon Nye.
  Fact 0.1: Simon Nye confirmed the third series at the BFI and Radio Times Television Festival on 8 April 2017.
  Fact 0.2: Simon Nye described the third series as having some exotic new animals.
  Fact 0.3: Simon Nye said production of the third series would begin in three weeks' time.
  Fact 0.4: Production of the third series would begin upon Keeley Hawes's arrival in Corfu for filming.
  Fact 0.5: The third series will be set in 1937.

Retrieved items:
<item 1>
The Durrells
Season Episodes Season Premiere Season Finale 6 3 April 2016 ( 2016 - 04 - 03 ) 8 May 2016 ( 2016 - 05 - 08 ) 6 23 April 2017 ( 2017 - 04 - 23 ) 28 May 2017 (
2017 - 05 - 28 ) Episodes ( edit ) Series 1 ( 2016 ) ( edit ) ( 1935 ) No . overall No. in series Title Directed by Written by Original air date UK viewers (
millions ) `` Episode 1 '' Steve Barron Simon Nye 3 April 2016 ( 2016 - 04 - 03 ) 8.81 The island of Corfu 's distinct contrast with England is what enthrals
Bournemouth mother Louisa Durrell to uproot her disenchanted family from a life of no prospects and venture into one with a lessened need for conformity .
However , the appeal becomes ever distant to see upon their arrival .
</item 1>

<item 2>
The Durrells
10 `` Episode 4 '' Edward Hall Simon Nye 14 May 2017 ( 2017 - 05 - 14 ) 5.96 The Durrells find themselves shut in when a torrential rainstorm hits Corfu , and
not only are the family dealing with the grumpiness emerging from Larry 's affliction with the mumps , but the unusual Mrs. Haddock ( arriving with Aunt
Hermione ) , who claims she is able to be in contact with the dead , and offers to conduct a seance for Louisa to engage with her deceased husband . Donald 's
insistence in conducting his tutoring duties proves annoying to Gerry , while Leslie 's aggravation grows as his indoors reclusion continues , and Margo 's also
, as her acne troubles remain unsolved .
</item 2>

<item 3>
The Durrells
Jump up ^ The episode 's world premiere date was at the BFI and Radio Times Television Festival on 8 April 2017 . Series 3 ( 2018 ) ( edit ) ( 1937 ) A third
series was confirmed to be in production by writer Simon Nye at the BFI and Radio Times Television Festival on 8 April 2017 . He described the third series as
having `` some exotic new animals '' , and that production would begin in three weeks ' time , upon Keeley Hawes 's arrival in Corfu for filming . It will be
set in 1937 . Reception ( edit ) Reception to the first episode was positive , with Gerard O'Donovan ( The Telegraph ) calling it `` a series that 's not only
sun - drenched and liberating , but also catches its source material 's high good humour without labouring it and weaves an authentic sense of the innocent
exoticism of the original , '' before awarding it four stars .
</item 3>

<item 4>
The Durrells
Jump up ^ `` Twitter - ITV Media '' . Twitter . Retrieved 11 April 2016 . Jump up ^ `` Digital Spy - Forums - The Ratings Thread ( Part 67 ) '' . Digital Spy
Forums . Retrieved 11 April 2016 . Jump up ^ `` BARB - Weekly Top 10 Programmes ( w / e 3rd April 2016 ) '' . Broadcasters ' Audience Research Board . Retrieved
11 April 2016 . Jump up ^ `` ITV Media - Press Releases - `` ITV recommissions hit drama The Durrells '' `` . ITV Media . Retrieved 16 April 2016 . Jump up ^ ``
ITV Press Centre - `` More Sun , Sea and Animals as the cast of The Durrells return to Corfu to film the second series of the ITV drama '' `` . ITV Press Centre
. ITV . Retrieved 12 August 2016 . Jump up ^ `` IMDb - The Durrells '' . Internet Movie Database . Retrieved 12 August 2016 .
</item 4>

<item 5>
The Durrells
The show and its episodes attained high ratings on IMDb , around 8 / 10 . BROADCAST ( edit ) Internationally , the series was acquired in Australia by the Seven
Network and premiered on 24 August 2016 . In the United States , PBS began airing the show , retitled as The Durrells in Corfu , on 16 October 2016 at 8pm . The
Durrells started screening in New Zealand on 26 October 2016 on Prime TV . In Canada , the Canadian Broadcasting Corporation began airing Series 1 on 13
September 2017 . In Spain , the series has been acquired by the streaming platform Filmin . A third series of The Durrells was announced by writer Simon Nye at
the BFI and Radio Times Television Festival on 8 April 2017 . It began filming in May 2017 and is expected to air on ITV in the Spring of 2018 .
</item 5>

<item 6>
The Durrells
The Durrells - wikipedia The Durrells Jump to : navigation , search The Durrells Genre Comedy - drama Based on The Corfu Trilogy by Gerald Durrell Written by
Simon Nye Theme music composer Ruth Barrett Country of origin United Kingdom Original language ( s ) English No. of series No. of episodes 12 Production
Executive producer ( s ) Lee Morris Sally Woodward Gentle Simon Nye Producer ( s ) Christopher Hall Cinematography Julian Court , James Aspinall Running time 46
-- 47 minutes Production company ( s ) Sid Gentle Films Masterpiece co-production Release Original network ITV Picture format 16 : 9 1080i Audio format Stereo
Original release 3 April 2016 ( 2016 - 04 - 03 ) -- present External links Website The Durrells ( also known as The Durrells in Corfu on American television )
is a British comedy - drama series based on Gerald Durrell 's three autobiographical books about his family 's four years ( 1935 -- 1939 ) on the Greek Island
of Corfu , which began airing on 3 April 2016 .
</item 6>

<item 7>
The Durrells
12 6 `` Episode 6 '' Edward Hall Simon Nye 28 May 2017 ( 2017 - 05 - 28 ) 5.57 Three different children are born as a fraught Leslie is on hand to help
Lugaretzia 's daughter give birth , Louisa aids with Florence 's , and Gerry is overwhelmed with exuberance at the prospect of some otter cubs - all of which ,
as well as Corfu 's rich culture and wildlife , helps Louisa realise she should refuse to fulfill Hugh 's wish for the two of them to return to England . Hugh ,
however , finds himself in a more dangerous situation , as Vasilia , in a last - ditch attempt to win him back , and in a frantic displeasing at his choosing of
Louisa , stabs him , and flees ; Larry turns up at her doorstep for one last liaison , and she rejects him , adding more disappointment to his day as he later
discovers he has missed everything exciting , an opinion soon put to rest when Donald , prior to leaving Corfu , engages in a fight with Margo 's conceited new
lover , Zoltan .
</item 7>

<item 8>
The Durrells
The series is written by Simon Nye , directed by Steve Barron and Roger Goldby , and produced by Christopher Hall . The executive producers are Lee Morris and
Sally Woodward Gentle. Lee Durrell , Gerald Durrell 's widow and director of the Durrell Wildlife Conservation Trust , acted as consultant . The series is
partly filmed on Corfu and at Ealing Studios in London . Contents ( hide ) 1 Story 2 Characters 3 Series overview 4 Episodes 4.1 Series 1 ( 2016 ) 4.2 Series 2
( 2017 ) 4.3 Series 3 ( 2018 ) 5 Reception 6 Broadcast 7 See also 8 References 9 External links Story ( edit ) The series begins in 1935 , when Louisa Durrell
suddenly announces that she and her four children will move from Bournemouth to the Greek island of Corfu . Her husband has died some years earlier and the
family is experiencing financial problems . A Homeric battle ensues as the family adapts to life on the island which , despite a lack of electricity , is cheap
and an earthly paradise .
</item 8>

<item 9>
The Durrells
Characters ( edit ) Main Keeley Hawes as Louisa Durrell Milo Parker as Gerry Durrell Josh O'Connor as Larry Durrell Daisy Waterstone as Margo Durrell Callum
Woodhouse as Leslie Durrell Lucy Black as Florence Petrides Yorgos Karamihos as Dr. Theo Stephanides Alexis Georgoulis as Spiros Halikiopoulos Leslie Caron as
Countess Mavrodaki Ulric von der Esch as Sven Lundblad Anna Savva as Lugaretzia Errika Bigiou as Vasilia ( series 2 ) Recurring James Cosmo as Captain Creech
Maximilian Befort as Max Manolis Emmanouel as Sotos Andrew Bicknell as Headmaster Graham Seed as Mr Trevitt Liz Watts as Nancy Ben Hall as Donald Hara - Joy
Ermidi as Alexia Yorgos Tryfonas as Market Trader Nick Orestis Chaniotakis as Monk Arsenis Grimmas as Guest House Manager Spiros Kasfikis as Durrell 's House
Owner Daniel Lapaine as Hugh Jarvis Series overview ( edit ) Season Episodes Season Premiere Season Finale 6 3 April 2016 ( 2016 -
</item 9>

<item 10>
The Durrells
5 5 `` Episode 5 '' Roger Goldby Simon Nye 1 May 2016 ( 2016 - 05 - 01 ) 6.93 A visit from some priggish relatives seems to deem the family 's immigration to
Corfu more temporary than first thought , and Louisa 's aunt 's insistence that they must return to England is made even more demanding by the revelation of her
relationship with Sven . Larry , despondent at the rejection of his novel by publishers , subdues himself into a life of labour -- soon discovering his
ineptness . Margo tries to balance her devotion to the Countess and her growing adoration for her gardener , and Gerry 's plans to embark into the world of
conservation are thrown into disarray by his attempts to feed his adopted baby owls . 6 6 `` Episode 6 '' Roger Goldby Simon Nye 8 May 2016 ( 2016 - 05 - 08 )
6.58 The family 's concerns over Sven 's true intentions are brought to light when Louisa realises that Sven 's romantic feelings for her are merely a ruse to
hide his homosexuality .
</item 10>
=== END ITEM id=1f71d00a931462c8 ===

=== ITEM id=af73b65fad07c9fa ===
Gold sentences and facts:
Sentence 0: The earliest predecessors of the eye were photoreceptor proteins that sense light , found even in unicellular organisms , called `` eyespots '' . Eyespots can only sense ambient brightness : they can distinguish light from dark , sufficient for photoperiodism and daily synchronization of circadian rhythms . They are insufficient for vision , as they can not distinguish shapes or determine the direction light is coming from . Eyespots are found in nearly all major animal groups , and are common among unicellular organisms , including euglena . The euglena 's eyespot , called a stigma , is located at its anterior end . It is a small splotch of red pigment which shades a collection of light sensitive crystals . Together with the leading flagellum , the eyespot allows the organism to move in response to light , often toward the light to assist in photosynthesis , and to predict day and night , the primary function of circadian rhythms . Visual pigments are located in the brains of more complex organisms , and are thought to have a role in synchronising spawning with lunar cycles . By detecting the subtle changes in night - time illumination , organisms could synchronise the release of sperm and eggs to maximise the probability of fertilisation .
  Fact 0.0: The earliest predecessors of the eye were photoreceptor proteins that sense light.
  Fact 0.1: The light-sensing photoreceptor proteins that were the earliest predecessors of the eye are found even in unicellular organisms.
  Fact 0.2: These early light-sensing structures are called 'eyespots'.
  Fact 0.3: Eyespots can only sense ambient brightness.
  Fact 0.4: Eyespots can distinguish light from dark.
  Fact 0.5: Sensing ambient brightness is sufficient for photoperiodism.
  Fact 0.6: Sensing ambient brightness is sufficient for daily synchronization of circadian rhythms.
  Fact 0.7: Eyespots are insufficient for vision.
  Fact 0.8: Eyespots cannot distinguish shapes.
  Fact 0.9: Eyespots cannot determine the direction light is coming from.
  Fact 0.10: Eyespots are found in nearly all major animal groups.
  Fact 0.11: Eyespots are common among unicellular organisms.
  Fact 0.12: Euglena is a unicellular organism with an eyespot.
  Fact 0.13: The euglena's eyespot is called a stigma.
  Fact 0.14: The euglena's stigma is located at its anterior end.
  Fact 0.15: The euglena's stigma is a small splotch of red pigment.
  Fact 0.16: The euglena's stigma shades a collection of light-sensitive crystals.
  Fact 0.17: Together with the leading flagellum, the euglena's eyespot allows the organism to move in response to light.
  Fact 0.18: The euglena often moves toward the light to assist in photosynthesis.
  Fact 0.19: The euglena's eyespot allows the organism to predict day and night.
  Fact 0.20: Predicting day and night is the primary function of circadian rhythms.
  Fact 0.21: Visual pigments are located in the brains of more complex organisms.
  Fact 0.22: Visual pigments are thought to have a role in synchronising spawning with lunar cycles.
  Fact 0.23: Organisms could detect subtle changes in night-time illumination.
  Fact 0.24: By detecting night-time illumination changes, organisms could synchronise the release of sperm and eggs.
  Fact 0.25: Synchronising the release of sperm and eggs maximises the probability of fertilisation.

Retrieved items:
<item 1>
Evolution of the eye
Oxford Journals. 96 ( 3 ) : 171 -- 184 . doi : 10.1093 / jhered / esi027 . PMID 15653558 . Retrieved 2008 - 04 - 26 . ^ Jump up to : MF Land ; RD Fernald ( 1992
) . `` The Evolution of Eyes '' . Annual Review of Neuroscience. 15 : 1 -- 29 . doi : 10.1146 / annurev. ne. 15.030192. 000245 . PMID 1575438 . Jump up ^ Autrum
, H ( 1979 ) . `` Introduction '' . In H. Autrum . Comparative Physiology and Evolution of Vision in Invertebrates - A : Invertebrate Photoreceptors . Handbook
of Sensory Physiology . VII / 6A . New York : Springer - Verlag . pp. 6 -- 9 . ISBN 3 - 540 - 08837 - 7 .
</item 1>

<item 2>
Evolution of the eye
However , he went on that despite the difficulty in imagining it , its evolution was perfectly feasible : ... if numerous gradations from a simple and imperfect
eye to one complex and perfect can be shown to exist , each grade being useful to its possessor , as is certainly the case ; if further , the eye ever varies
and the variations be inherited , as is likewise certainly the case and if such variations should be useful to any animal under changing conditions of life ,
then the difficulty of believing that a perfect and complex eye could be formed by natural selection , though insuperable by our imagination , should not be
considered as subversive of the theory . He suggested a stepwise evolution from `` an optic nerve merely coated with pigment , and without any other mechanism
'' to `` a moderately high stage of perfection '' , and gave examples of existing intermediate steps . Darwin 's suggestions were soon shown to be correct , and
current research is investigating the genetic mechanisms underlying eye development and evolution . Biologist D.E. Nilsson has independently theorized about
four general stages in the evolution of a vertebrate eye from a patch of photoreceptors .
</item 2>

<item 3>
Evolution of the eye
In both vertebrates and octopodes , 1 represents the retina , 2 represents the nerve fibers , and 3 represents the optic nerve . Main article : Evolutionary
baggage The eyes of many animals record their evolutionary history in their contemporary anatomy . The vertebrate eye , for instance , is built `` backwards and
upside down '' , requiring `` photons of light to travel through the cornea , lens , aqueous fluid , blood vessels , ganglion cells , amacrine cells ,
horizontal cells , and bipolar cells before they reach the light - sensitive rods and cones that transduce the light signal into neural impulses , which are
then sent to the visual cortex at the back of the brain for processing into meaningful patterns . '' While such a construct has some drawbacks , it also allows
the outer retina of the vertebrates to sustain higher metabolic activities as compared to the non-inverted design . It also allowed for the evolution of the
choroid layer , including the retinal pigment epithelial ( RPE ) cells , which play an important role in protecting the photoreceptive cells from photo -
oxidative damage .
</item 3>

<item 4>
Evolution of the eye
Jump up ^ Dawkins , Richard ( 1986 ) . The Blind Watchmaker . ^ Jump up to : Schoenemann , B. ; Liu , J.N. ; Shu , D.G. ; Han , J. ; Zhang , Z.F. ( 2008 ) . ``
A miniscule optimized visual system in the Lower Cambrian '' . Lethaia. 42 ( 3 ) : 265 -- 273 . doi : 10.1111 / j. 1502 - 3931.2008. 00138. x . Jump up ^ Ali ,
M.A. and M.A. Klyne. 1985 . Vision in vertebrates . New York : Plenum Press Jump up ^ Fernald , Russell D. ( 2001 ) . The Evolution of Eyes : Why Do We See What
We See ? Karger Gazette 64 : `` The Eye in Focus '' . Jump up ^ Fernald , Russell D. ( 1998 ) . Aquatic Adaptations in Fish Eyes . New York , Springer .
</item 4>

<item 5>
Evolution of the eye
Optics & Laser Technology . 43 ( 2 ) : 323 -- 329 . Bibcode : 2011OptLT ... 43 ... 323P . doi : 10.1016 / j. optlastec. 2008.12. 020 . Jump up ^ Parker , Andrew
( 2003 ) . In the Blink of an Eye : How Vision Sparked the Big Bang of Evolution . Cambridge , MA : Perseus Pub . ISBN 0 - 7382 - 0607 - 5 . ^ Jump up to :
Nilsson , D-E ; Pelger S ( 1994 ) . `` A pessimistic estimate of the time required for an eye to evolve '' . Proceedings of the Royal Society B. 256 ( 1345 ) :
53 -- 58 . doi : 10.1098 / rspb. 1994.0048 . PMID 8008757 . Jump up ^ Nilsson , D.E. ( 1996 ) . `` Eye ancestry : old genes for new eyes '' . Current Biology .
</item 5>

<item 6>
Evolution of the eye
`` Eye ancestry : old genes for new eyes '' . Current Biology . 6 ( 1 ) : 39 -- 42 . doi : 10.1016 / S0960 - 9822 ( 02 ) 00417 - 7 . PMID 8805210 . Jump up ^
Zinovieva , R. ; Piatigorsky , J. ; Tomarev , S.I. ( 1999 ) . `` O - Crystallin , arginine kinase and ferritin from the octopus lens '' . Biochimica et
Biophysica Acta ( BBA ) - Protein Structure and Molecular Enzymology. 1431 ( 2 ) : 512 -- 517 . doi : 10.1016 / S0167 - 4838 ( 99 ) 00066 - 7 . ^ Jump up to :
Scotland , R.W. ( 2010 ) . `` Deep homology : A view from systematics '' . BioEssays. 32 ( 5 ) : 438 -- 449 . doi : 10.1002 / bies.
</item 6>

<item 7>
Evolution of the eye
How fast a circular patch of photoreceptor cells evolve into a fully functional vertebrate eye has been estimated based on rates of mutation , relative
advantage to the organism , and natural selection . However , the time needed for each state was consistently overestimated and the generation time was set to
one year , which is common in small animals . Even with these pessimistic values , the vertebrate eye would still evolve from a patch of photoreceptor cells in
less than 364,000 years . One origin or many ? ( edit ) Whether the eye evolved once or many times depends on the definition of an eye . All eyed animals share
much of the genetic machinery for eye development . This suggests that the ancestor of eyed animals had some form of light - sensitive machinery -- even if it
was not a dedicated optical organ . However , even photoreceptor cells may have evolved more than once from molecularly similar chemoreceptor cells . Probably ,
photoreceptor cells existed long before the Cambrian explosion .
</item 7>

<item 8>
Evolution of the eye
This suggests that when the two lineages diverged in the Precambrian , they had only very primitive light receptors , which developed into more complex eyes
independently . Early eyes ( edit ) The basic light - processing unit of eyes is the photoreceptor cell , a specialized cell containing two types of molecules
in a membrane : the opsin , a light - sensitive protein , surrounding the chromophore , a pigment that distinguishes colors . Groups of such cells are termed ``
eyespots '' , and have evolved independently somewhere between 40 and 65 times . These eyespots permit animals to gain only a very basic sense of the direction
and intensity of light , but not enough to discriminate an object from its surroundings . Developing an optical system that can discriminate the direction of
light to within a few degrees is apparently much more difficult , and only six of the thirty - some phyla possess such a system . However , these phyla account
for 96 % of living species . The planarian has `` cup '' eyespots that can slightly distinguish light direction .
</item 8>

<item 9>
Evolution of the eye
The camera eyes of cephalopods , in contrast , are constructed the `` right way out '' , with the nerves attached to the rear of the retina . This means that
they do not have a blind spot . This difference may be accounted for by the origins of eyes ; in cephalopods they develop as an invagination of the head surface
whereas in vertebrates they originate as an extension of the brain . Footnotes ( edit ) Jump up ^ David Berlinski , an intelligent design proponent , questioned
the basis of the calculations , and the author of the original paper refuted Berlinski 's criticism . Berlinski , David ( April 2001 ) . `` Commentary magazine
'' . Nilsson , Dan - E. `` Beware of Pseudo-science : a response to David Berlinski 's attack on my calculation of how long it takes for an eye to evolve '' .
`` Evolution of the Eye '' on PBS Jump up ^ The precise number varies from author to author . See also ( edit ) Ocelloid References ( edit ) Jump up ^ `` '' An
important cue for understanding eye evolution is the distinction between different types of photoreceptor cells .
</item 9>

<item 10>
Evolution of the eye
Animal Eyes ( 2 ed . ) . Oxford : Oxford University Press . pp. 1 -- 22 . ISBN 978 - 0199581146 . Journal Evolution : Education and Outreach Volume 1 , Number 4
/ October 2008 . Special Issue : The Evolution of Eyes . 26 articles , free access . Ivan R. Schwab ( 2012 ) . Evolution 's Witness : How Eyes Evolved . New
York : Oxford University Press . ISBN 9780195369748 . Hayakawa S , Takaku Y , Hwang JS , Horiguchi T , Suga H , Gehring W , et al. ( 2015 ) . `` Function and
evolutionary origin of unicellular camera - type eye structure '' . PLoS ONE . 10 ( 3 ) : e0118415 . Bibcode : 2015PLoSO ... 1018415H . doi : 10.1371 / journal.
pone. 0118415 . PMC 4348419 . PMID 25734540 . Greuet , C ( 1968 ) .
</item 10>

<item 11>
Evolution of the eye
( These may happen before or after crystal deposition , or not at all . ) Separation of the forward layer again forms a humour , the aqueous humour . This
increases refractive power and again eases circulatory problems . Formation of a nontransparent ring allows more blood vessels , more circulation , and larger
eye sizes . This flap around the perimeter of the lens also masks optical imperfections , which are more common at lens edges . The need to mask lens
imperfections gradually increases with lens curvature and power , overall lens and eye size , and the resolution and aperture needs of the organism , driven by
hunting or survival requirements . This type is now functionally identical to the eye of most vertebrates , including humans . Indeed , `` the basic pattern of
all vertebrate eyes is similar . '' Other developments ( edit ) Color vision ( edit ) This section needs additional citations for verification . Please help
improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2016 ) ( Learn how and when to
remove this template message ) Five classes of visual opsins are found in vertebrates .
</item 11>

<item 12>
Evolution of the eye
`` Eye evolution and its functional basis '' . Visual Neuroscience. 30 : 5 -- 20 . doi : 10.1017 / s0952523813000035 . ^ Jump up to : Nilsson , D. - E. ; Pelger
, S. ( 1994 ) . `` A pessimistic estimate of the time required for an eye to evolve '' . Proceedings of the Royal Society B : Biological Sciences . 256 : 53 --
58 . doi : 10.1098 / rspb. 1994.0048 . PMID 8008757 . Jump up ^ Young , G.C. ( 2008 ) . `` Early evolution of the vertebrate eye -- fossil evidence '' . Evo Edu
Outreach. 1 : 427 -- 438 . doi : 10.1007 / s12052 - 008 - 0087 - y . Jump up ^ Parker , A.R. ( 2009 ) . `` On the origin of optics '' . Optics & Laser
Technology . 43 ( 2 ) : 323 -- 329 .
</item 12>

<item 13>
Evolution of the eye
PMID 25734540 . Greuet , C ( 1968 ) . `` Organisation ultrastructurale de l'ocelle de deux Peridiniens Warnowiidae , Erythropsis pavillardi Kofoid et Swezy et
Warnowia pulchra Schiller '' . Protistologica. 4 : 209 -- 230 . Gregory S. Gavelis , Shiho Hayakawa , Richard A. White III , Takashi Gojobori , Curtis A. Suttle
, Patrick J. Keeling , Brian S. Leander ( 2015 ) . `` Eye - like ocelloids are built from different endosymbiotically acquired components '' . Nature . 523 :
204 -- 7 . Bibcode : 2015Natur. 523 ... 204G . doi : 10.1038 / nature14593 . PMID 26131935 . CS1 maint : Uses authors parameter ( link ) Oakley , Todd H. ;
Speiser , Daniel I. ( 2015 ) . `` How Complexity Originates : The Evolution of Animal Eyes '' .
</item 13>

<item 14>
Evolution of the eye
Nilsson and S. Pelger estimated in a classical paper how many generations are needed to evolve a complex eye in vertebrates . Another researcher , G.C. Young ,
has used the fossil record to infer evolutionary conclusions , based on the structure of eye orbits and openings in fossilized skulls for blood vessels and
nerves to go through . All this adds to the growing amount of evidence that supports Darwin 's theory . Rate of evolution ( edit ) The first fossils of eyes
found to date are from the lower Cambrian period ( about 540 million years ago ) . The lower Cambrian had a burst of apparently rapid evolution , called the ``
Cambrian explosion '' . One of the many hypotheses for `` causes '' of the Cambrian explosion is the `` Light Switch '' theory of Andrew Parker : It holds that
the evolution of eyes started an arms race that accelerated evolution . Before the Cambrian explosion , animals may have sensed light , but did not use it for
fast locomotion or navigation by vision . The rate of eye evolution is difficult to estimate , because the fossil record , particularly of the lower Cambrian ,
is poor .
</item 14>

<item 15>
Evolution of the eye
1 ( 4 ) : 439 -- 447 . doi : 10.1007 / s12052 - 008 - 0084 - 1 . ISSN 1936 - 6426 . Further reading ( edit ) Lamb TD , Collin SP , Pugh EN ( December 2007 ) .
`` Evolution of the vertebrate eye : opsins , photoreceptors , retina and eye cup '' . Nat. Rev. Neurosci. 8 ( 12 ) : 960 -- 76 . doi : 10.1038 / nrn2283 . PMC
3143066 . PMID 18026166 . Illustration . Review Lamb , TD ( 2011 ) . `` Evolution of the Eye '' ( PDF ) . Scientific American . 305 : 64 -- 69 . doi : 10.1038 /
scientificamerican0711 - 64 . Land , Michael F. ; Nilsson , Dan - Eric ( 2012 ) . `` The origin of vision '' . Animal Eyes ( 2 ed . ) . Oxford : Oxford
University Press .
</item 15>

<item 16>
Evolution of the eye
`` How Complexity Originates : The Evolution of Animal Eyes '' . Annual Review of Ecology , Evolution , and Systematics. 46 : 237 -- 260 . doi : 10.1146 /
annurev - ecolsys - 110512 - 135907 . Ed Young ; photographs by David Liittschwager ( February 2016 ) . `` Inside the Eye : Nature 's Most Exquisite Creation ''
. National Geographic . 229 ( 2 ) : 30 -- 57 . External links ( edit ) `` Evolution of the Eye '' . WGBH Educational Foundation and Clear Blue Sky Productions .
PBS . 2001 . Creationism Disproved ? Video from the National Center for Science Education on the evolution of the eye Evolution : Education and Outreach Special
Issue : Evolution and Eyes volume 1 , number 4 , October 2008 , pages 351 - 559 . ISSN 1936 - 6426 ( Print ) 1936 - 6434 ( Online ) Evolutionary biology
Evolutionary history of life Index of evolutionary biology articles Introduction Outline of evolution Timeline of evolution Evolution Abiogenesis Adaptation
Adaptive radiation Cladistics
</item 16>

<item 17>
Evolution of the eye
149 Jump up ^ Lee , M.S.Y. ; Jago , J.B. ; Garcia - Bellido , D.C. ; Edgecombe , G.E. ; Gehling , J. G ; Paterson , J.R. ( 2011 ) . `` Modern optics in
exceptionally preserved eyes of Early Cambrian arthropods from Australia '' . Nature . 474 : 631 -- 634 . doi : 10.1038 / nature10097 . PMID 21720369 . ^ Jump
up to : Darwin , Charles ( 1859 ) . On the Origin of Species . London : John Murray . Jump up ^ Gehring WJ ( 2005 ) . `` New perspectives on eye development and
the evolution of eyes and photoreceptors '' . J. Hered. 96 ( 3 ) : 171 -- 84 . doi : 10.1093 / jhered / esi027 . PMID 15653558 . Jump up ^ Nilsson , D. - E. (
2013 ) . `` Eye evolution and its functional basis '' . Visual Neuroscience.
</item 17>

<item 18>
Evolution of the eye
Eyes are adapted to the various requirements of their owners . They vary in their visual acuity , the range of wavelengths they can detect , their sensitivity
in low light , their ability to detect motion or to resolve objects , and whether they can discriminate colours . Contents ( hide ) 1 History of research 2 Rate
of evolution 3 One origin or many ? 4 Stages of eye evolution 4.1 Early eyes 4.2 Lens formation and diversification 4.3 Other developments 4.3. 1 Color vision
4.3. 2 Polarization vision 4.3. 3 Focusing mechanism 4.3. 4 Location 5 Evolutionary baggage 6 Footnotes 7 See also 8 References 9 Further reading 10 External
links History of research ( edit ) The human eye , showing the iris In 1802 , philosopher William Paley called it a miracle of `` design '' . Charles Darwin
himself wrote in his Origin of Species , that the evolution of the eye by natural selection seemed at first glance `` absurd in the highest possible degree '' .
</item 18>

<item 19>
Evolution of the eye
Evolution of the eye - wikipedia Evolution of the eye Jump to : navigation , search Major stages in the evolution of the eye in vertebrates . The evolution of
the eye is attractive to study , because the eye distinctively exemplifies an analogous organ found in many animal forms . Complex , image - forming eyes have
evolved independently several times . The evolutionary geneticist Walter Gering holds a different opinion . According his theory , the genes engaged with
photoreceptor cells ( so called Pax 6 genes ) appeared probably at once in the life history , at a very early stage of the evolution . Probably , the complex ,
image forming kinds of eyes are at least five : Chidaria - lens eye , complex eye ; Molluscs - lens eye , everse retina ; Annelids - lens eye , everse retina ;
Arthropods - facet eye ; Vertebrate - lens eye , inverse retina Complex eyes appeared first within the few million years of the Cambrian explosion . From before
the Cambrian , no evidence of eyes has survived , but diverse eyes are known from the Burgess shale of the Middle Cambrian , and from the slightly older Emu Bay
Shale .
</item 19>

<item 20>
Evolution of the eye
PMID 7892602 . Jump up ^ Tomarev , S.I. ; Callaerts , P. ; Kos , L. ; Zinovieva , R. ; Halder , G. ; Gehring , W. ; Piatigorsky , J. ( 1997 ) . `` Squid Pax - 6
and eye development '' . Proceedings of the National Academy of Sciences of the United States of America . 94 ( 6 ) : 2421 -- 2426 . Bibcode : 1997PNAS ...
94.2421 T . doi : 10.1073 / pnas. 94.6. 2421 . PMC 20103 . PMID 9122210 . ^ Jump up to : Gehring , W.J. ( 13 January 2005 ) . `` New Perspectives on Eye
Development and the Evolution of Eyes and Photoreceptors '' ( Full text ) . Journal of Heredity . Oxford Journals. 96 ( 3 ) : 171 -- 184 .
</item 20>
=== END ITEM id=af73b65fad07c9fa ===
