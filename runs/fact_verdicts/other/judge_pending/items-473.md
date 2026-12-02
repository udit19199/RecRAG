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

=== ITEM id=a885dd007da3202a ===
Gold sentences and facts:
Sentence 0: The Cylinder 's text has traditionally been seen by biblical scholars as corroborative evidence of Cyrus ' policy of the repatriation of the Jewish people following their Babylonian captivity ( an act that the Book of Ezra attributes to Cyrus ) , as the text refers to the restoration of cult sanctuaries and repatriation of deported peoples . This interpretation has been disputed , as the text identifies only Mesopotamian sanctuaries , and makes no mention of Jews , Jerusalem , or Judea . The Cylinder has also been referred to by Mohammad Reza Pahlavi , the last Shah of Iran as the first declaration of universal human rights , a view rejected by some historians as anachronistic and a misunderstanding of the Cylinder 's generic nature as a typical statement made by a new monarch at the beginning of his reign . Neil MacGregor , Director of the British Museum , has stated that the cylinder was `` the first attempt we know about running a society , a state with different nationalities and faiths -- a new kind of statecraft . '' It was adopted as a national symbol of Iran by the Imperial State which put it on display in Tehran in 1971 to commemorate 2,500 year celebration of the Persian Empire . On October 14 , the Mohammad Reza Shah 's sister , Princess Ashraf Pahlavi , presented the United Nations Secretary General U Thant with a replica of the Cylinder . The princess asserted that `` the heritage of Cyrus was the heritage of human understanding , tolerance , courage , compassion and , above all , human liberty '' .
  Fact 0.0: The Cylinder's text has traditionally been seen by biblical scholars as corroborative evidence of Cyrus' policy of repatriating the Jewish people after their Babylonian captivity.
  Fact 0.1: The Book of Ezra attributes the repatriation of the Jewish people after their Babylonian captivity to Cyrus.
  Fact 0.2: The Cylinder's text refers to the restoration of cult sanctuaries.
  Fact 0.3: The Cylinder's text refers to the repatriation of deported peoples.
  Fact 0.4: The interpretation of the Cylinder's text as evidence of Cyrus' repatriation policy has been disputed.
  Fact 0.5: The Cylinder's text identifies only Mesopotamian sanctuaries.
  Fact 0.6: The Cylinder's text makes no mention of Jews, Jerusalem, or Judea.
  Fact 0.7: Mohammad Reza Pahlavi, the last Shah of Iran, referred to the Cylinder as the first declaration of universal human rights.
  Fact 0.8: Some historians reject the view that the Cylinder is the first declaration of universal human rights.
  Fact 0.9: Some historians consider the view that the Cylinder is the first declaration of universal human rights anachronistic.
  Fact 0.10: Some historians consider the view that the Cylinder is the first declaration of universal human rights a misunderstanding of the Cylinder's generic nature.
  Fact 0.11: The Cylinder is a typical statement made by a new monarch at the beginning of his reign.
  Fact 0.12: Neil MacGregor, Director of the British Museum, has stated that the Cylinder was "the first attempt we know about running a society, a state with different nationalities and faiths -- a new kind of statecraft."
  Fact 0.13: The Imperial State of Iran adopted the Cylinder as a national symbol of Iran.
  Fact 0.14: The Imperial State put the Cylinder on display in Tehran in 1971.
  Fact 0.15: The 1971 display in Tehran commemorated the 2,500 year celebration of the Persian Empire.
  Fact 0.16: On October 14, Princess Ashraf Pahlavi, the sister of Mohammad Reza Shah, presented United Nations Secretary General U Thant with a replica of the Cylinder.
  Fact 0.17: Princess Ashraf Pahlavi asserted that "the heritage of Cyrus was the heritage of human understanding, tolerance, courage, compassion and, above all, human liberty."

Retrieved items:
<item 1>
United States Bill of Rights
Constitution , and crafted to address the objections raised by Anti-Federalists , the Bill of Rights amendments add to the Constitution specific guarantees of
personal freedoms and rights , clear limitations on the government 's power in judicial and other proceedings , and explicit declarations that all powers not
specifically delegated to Congress by the Constitution are reserved for the states or the people . The concepts codified in these amendments are built upon
those found in several earlier documents , including the Virginia Declaration of Rights and the English Bill of Rights , along with earlier documents such as
Magna Carta ( 1215 ) . In practice , the amendments had little impact on judgments by the courts for the first 150 years after ratification . On June 8 , 1789 ,
Representative James Madison introduced nine amendments to the Constitution in the House of Representatives . Among his recommendations Madison proposed opening
up the Constitution and inserting specific rights limiting the power of Congress in Article One , Section 9 . Seven of these limitations would become part of
the ten ratified Bill of Rights amendments .
</item 1>

<item 2>
Fundamental rights in India
They are covered in Part III ( Articles 12 to 35 ) of Indian constitution . Contents ( hide ) 1 Genesis 2 Significance and characteristics 3 Right to equality 4
Right to freedom 5 Right against exploitation 6 Right to freedom of religion 7 Right to life 8 Cultural and Educational rights 9 Right to constitutional
remedies 10 Right to Privacy 11 Critical analysis 12 Amendments 13 Fundamental rights not sacrosanct 13.1 Validity of Article 31B 13.2 Amendment to Article 31C
13.3 Right to property 13.4 Right to education 14 See also 15 References 16 Footnotes Genesis ( edit ) The development of constitutionally guaranteed
fundamental human rights in India was inspired by historical examples such as England 's Bill of Rights ( 1689 ) , the United States Bill of Rights ( approved
on 17 September 1787 , final ratification on 15 December 1791 ) and France 's Declaration of the Rights of Man ( created during the revolution of 1789 , and
ratified on 26 August 1789 ) .
</item 2>

<item 3>
Cyrus Cylinder
Pahlavi Iranian government 's view ( edit ) Cyrus Cylinder at the center of the official emblem of 2,500 year celebration of the Persian Empire at Pahlavi
Iranian imperial era The Cyrus Cylinder was dubbed the `` first declaration of human rights '' by the pre-Revolution Iranian government , a reading prominently
advanced by Shah Mohammed Reza Pahlavi , in a 1967 book , The White Revolution of Iran . The Shah identified Cyrus as a key figure in government ideology and
associated his government with the Achaemenids . He wrote that `` the history of our empire began with the famous declaration of Cyrus , which , for its
advocacy of humane principles , justice and liberty , must be considered one of the most remarkable documents in the history of mankind . '' The Shah described
Cyrus as the first ruler in history to give his subjects `` freedom of opinion and other basic rights '' . In 1968 , the Shah opened the first United Nations
Conference on Human Rights in Tehran by saying that the Cyrus Cylinder was the precursor to the modern Universal Declaration of Human Rights .
</item 3>

<item 4>
United States Bill of Rights
Bordewich , Fergus M. The First Congress : How James Madison , George Washington , and a Group of Extraordinary Men Invented the Government ( 2016 ) on 1789 --
1791 . Cogan , Neil H. ( 2015 ) . The Complete Bill of Rights : The Drafts , Debates , Sources , and Origins . Second edition . New York : Oxford University
Press . Schwartz , Bernard ( 1992 ) . The great rights of mankind : a history of the American Bill of Rights . Rowman & Littlefield . ISBN 978 - 0 - 945612 - 28
- 5 -- via Google Books . Smith , Rich ( 2007 ) . The Bill of Rights : Defining Our Freedoms . ABDO . ISBN 978 - 1 - 59928 - 913 - 7 -- via Google Books . Stair
, Nancy L. ( 2003 ) . The Bill of Rights : a primary source investigation into the first ten amendments of the Constitution . The Rosen Publishing Group . p. 53
.
</item 4>

<item 5>
United States Bill of Rights
wikipedia.org/w/index.php?title=United_States_Bill_of_Rights&oldid=838149973 '' Categories : 1st United States Congress 1791 in American politics 1791 in
American law Amendments to the United States Constitution American Enlightenment George Mason History of the United States ( 1789 -- 1849 ) James Madison
National human rights instruments Official documents of the United States Presidency of George Washington United States Constitution Hidden categories :
Subscription required using via Pages containing links to subscription - only content Wikipedia indefinitely semi-protected pages Wikipedia indefinitely move -
protected pages Good articles Use mdy dates from January 2017 Articles containing potentially dated statements from 2016 All articles containing potentially
dated statements Articles with Encyclopædia Britannica links Articles with Project Gutenberg links Articles with LibriVox links Wikipedia articles with VIAF
identifiers Wikipedia articles with LCCN identifiers Wikipedia articles with GND identifiers Talk View source Contents About Wikipedia Wikibooks Wikiquote
Wikisource Languages Azərbaycanca Беларуская Български Català Čeština Deutsch Eesti Ελληνικά Español Esperanto فارسی Français
</item 5>

<item 6>
United States Bill of Rights
`` American Indians and the Constitution '' . Encyclopedia of the American Constitution . -- via HighBeam Research ( subscription required ) . Retrieved July 16
, 2013 . Jump up ^ `` Primary Documents in American History '' , Library of Congress ^ Jump up to : Jeffrey Jowell and Jonathan Cooper ( 2002 ) . Understanding
Human Rights Principles . Oxford and Portland , Oregon : Hart Publishing . p. 180 . ISBN 9781847313157 . Retrieved 16 March 2017 . ^ Jump up to : Loveland , Ian
( 2002 ) . `` Chapter 18 -- Human Rights I : Traditional Perspectives '' . Constitutional Law , Administrative Law , and Human Rights : A Critical Introduction
( Seventh ed . ) . London : Oxford University Press . p. 559 . ISBN 9780198709039 . Retrieved 16 March 2017 . ^ Jump up to : Jayawickrama , Nihal ( 2002 ) . The
Judicial Application of Human Rights Law : National , Regional and International Jurisprudence . Cambridge : Cambridge University Press . p.
</item 6>

<item 7>
Fundamental rights in India
A notable development during that period having significant effect on the Indian constitution took place on 10 December 1948 when the United Nations General
Assembly adopted the Universal Declaration of Human Rights and called upon all member states to adopt these rights in their respective constitutions . The
fundamental rights were included in the First Draft Constitution ( February 1948 ) , the Second Draft Constitution ( 17 October 1948 ) and final Third Draft
Constitution ( 26 November 1949 ) , prepared by the Drafting Committee . Significance and characteristics ( edit ) The fundamental rights were included in the
constitution because they were considered essential for the development of the personality of every individual and to preserve human dignity . The writers of
the constitution regarded democracy of no avail if civil liberties , like freedom of speech and religion were not recognised and protected by the State .
According to them , `` democracy '' is , in essence , a government by opinion and therefore , the means of formulating public opinion should be secured to the
people of a democratic nation . For this purpose , the constitution guaranteed to all the citizens of India the freedom of speech and expression and various
other freedoms in the form of the fundamental rights .
</item 7>

<item 8>
Cyrus Cylinder
The Cylinder has also been referred to by Mohammad Reza Pahlavi , the last Shah of Iran as the first declaration of universal human rights , a view rejected by
some historians as anachronistic and a misunderstanding of the Cylinder 's generic nature as a typical statement made by a new monarch at the beginning of his
reign . Neil MacGregor , Director of the British Museum , has stated that the cylinder was `` the first attempt we know about running a society , a state with
different nationalities and faiths -- a new kind of statecraft . '' It was adopted as a national symbol of Iran by the Imperial State which put it on display in
Tehran in 1971 to commemorate 2,500 year celebration of the Persian Empire . On October 14 , the Mohammad Reza Shah 's sister , Princess Ashraf Pahlavi ,
presented the United Nations Secretary General U Thant with a replica of the Cylinder . The princess asserted that `` the heritage of Cyrus was the heritage of
human understanding , tolerance , courage , compassion and , above all , human liberty '' .
</item 8>

<item 9>
Two Treatises of Government
It is evident that all human beings -- as creatures belonging to the same species and rank and born indiscriminately with all the same natural advantages and
faculties -- are equal amongst themselves . They have no relationship of subordination or subjection unless God ( the lord and master of them all ) had clearly
set one person above another and conferred on him an undoubted right to dominion and sovereignty . The work of Thomas Hobbes made theories based upon a state of
nature popular in 17th - century England , even as most of those who employed such arguments were deeply troubled by his absolutist conclusions . Locke 's state
of nature can be seen in light of this tradition . There is not and never has been any divinely ordained monarch over the entire world , Locke argues . However
, the fact that the natural state of humanity is without an institutionalized government does not mean it is lawless . Human beings are still subject to the
laws of God and nature . In contrast to Hobbes , who posited the state of nature as a hypothetical possibility , Locke takes great pains to show that such a
state did indeed exist .
</item 9>

<item 10>
United States Bill of Rights
In an FBI sting operation , it was recovered in 2003 . The copy retained by the First Congress has been on display ( along with the Constitution and the
Declaration of Independence ) in the Rotunda for the Charters of Freedom room at the National Archives Building in Washington , D.C. since December 13 , 1952 .
After fifty years on display , signs of deterioration in the casing were noted , while the documents themselves appeared to be well preserved . Accordingly ,
the casing was updated and the Rotunda rededicated on September 17 , 2003 . In his dedicatory remarks , President George W. Bush stated , `` The true ( American
) revolution was not to defy one earthly power , but to declare principles that stand above every earthly power -- the equality of each person before God , and
the responsibility of government to secure the rights of all . '' In 1941 , President Franklin D. Roosevelt declared December 15 to be Bill of Rights Day ,
commemorating the 150th anniversary of the ratification of the Bill of Rights .
</item 10>

<item 11>
Cyrus Cylinder
The Iranian lawyer Hirad Abtahi argues that viewing the Cylinder as merely `` an instrument of legitimizing royal rule '' is unjustified , as Cyrus issued the
document and granted those rights when he was at the height of his power , with neither popular opposition nor visible external threat to force his hand . A
former Iranian prime minister , Hassan Pirnia , writing in the early 20th century , characterizes the Cylinder as `` discuss ( ing ) human rights in a way
unique for the era , dealing with ways to protect the honor , prestige , and religious beliefs of all the nations dependent to Iran in those days . ''
Exhibition history ( edit ) The Cyrus Cylinder in Room 55 of the British Museum in London The Cyrus Cylinder has been displayed in the British Museum since its
formal acquisition in 1880 . It has been loaned four times -- twice to Iran , between 7 -- 22 October 1971 in conjunction with the 2,500 year celebration of the
Persian Empire and again from September -- December 2010 , once to Spain from March -- June 2006 , and once to the United States in a traveling exhibition from
March -- October 2013 . Many replicas have been made .
</item 11>

<item 12>
Cyrus Cylinder
D. Fairchild Ruggles and Helaine Silverman describe the Shah 's aim as being to legitimise the Iranian nation and his own regime , and to counter the growing
influence of Islamic fundamentalism by creating an alternative narrative rooted in the ancient Persian past . Writing in the immediate aftermath of the Shah 's
anniversary commemorations , the British Museum 's C.B.F. Walker comments that the `` essential character of the Cyrus Cylinder ( is not ) a general declaration
of human rights or religious toleration but simply a building inscription , in the Babylonian and Assyrian tradition , commemorating Cyrus 's restoration of the
city of Babylon and the worship of Marduk previously neglected by Nabonidus . '' Two professors specialising in the history of the ancient Near East , Bill T.
Arnold and Piotr Michalowski , comment : `` Generically , it belongs with other foundation deposit inscriptions ; it is not an edict of any kind , nor does it
provide any unusual human rights declaration as is sometimes claimed . '' Lloyd Llewellyn - Jones of the University of Edinburgh notes that `` there is nothing
in the text '' that suggests the concept of human rights .
</item 12>

<item 13>
Cyrus Cylinder
Newly crowned kings of Babylon would make public declarations of their own righteousness when beginning their reigns , often in the form of declarations that
were deposited in the foundations of public buildings . Some contained messages , while others did not , and they had a number of purposes : elaboration of a
building 's value , commemoration of the ruler or builder and the magical sanctification of the building , through the invocation of divine protection . The
cylinder was not intended to be seen again after its burial , but the text inscribed on it would have been used for public purposes . Archive copies were kept
of important inscriptions and the Cylinder 's text may likewise have been copied . In January 2010 , the British Museum announced that two cuneiform tablets in
its collection had been found to be inscribed with the same text as that on the Cyrus Cylinder , which , according to the Museum , `` show that the text of the
Cylinder was probably a proclamation that was widely distributed across the Persian Empire . ''
</item 13>

<item 14>
Cyrus Cylinder
Cyrus 's declaration stresses his legitimacy as the king , and is a conspicuous statement of his respect for the religious and political traditions of Babylon .
The British Museum and scholars of the period describe it as an instrument of ancient Mesopotamian propaganda . The text is a royal building inscription , a
genre which had no equivalent in Old Persian literature . It illustrates how Cyrus co-opted local traditions and symbols to legitimize his conquest and control
of Babylon . Many elements of the text were drawn from long - standing Mesopotamian themes of legitimizing rule in Babylonia : the preceding king is reprimanded
and he is proclaimed to have been abandoned by the gods for his wickedness ; the new king has gained power through the divine will of the gods ; the new king
rights the wrongs of his predecessor , addressing the welfare of the people ; the sanctuaries of the gods are rebuilt or restored , offerings to the gods are
made or increased and the blessings of the gods are sought ; and repairs are made to the whole city , in the manner of earlier rightful kings . Both continuity
and discontinuity are emphasized in the text of the Cylinder .
</item 14>

<item 15>
Cyrus Cylinder
Iranian Nobel Peace Prize winner Shirin Ebadi in her acceptance speech described Cyrus as `` the very emperor who proclaimed at the pinnacle of power 2,500
years ago that ... he would not reign over the people if they did not wish it '' . Similarly , in a 2006 speech , United States President George W. Bush
referred to Cyrus , declaring that his people had `` the right to worship God in freedom '' -- a statement made nowhere in the text of the Cylinder . Associated
fragments ( edit ) The British Museum announced in January 2010 that two inscribed clay fragments , which had been in the Museum 's collection since 1881 , had
been identified as part of a cuneiform tablet that was inscribed with the same text as the Cyrus Cylinder . The fragments had come from the small site of Dailem
near Babylon and the identification was made by Professor Wilfred Lambert , formerly of the University of Birmingham , and Irving Finkel , curator in charge of
the Museum 's Department of the Middle East .
</item 15>

<item 16>
Cyrus Cylinder
121 ( author unknown ) ; Jump up ^ Damien Kingsbury , Human Rights in Asia : A Reassessment of the Asian Values Debate ( Macmillan , 2008 ) page 21 ; Sabine C.
Carey , The Politics of Human Rights : The Quest for Dignity ( 2010 ) p 19 ; Paul Gordon Lauren , The Evolution of International Human Rights ( 2003 ) Page 11 ;
Willem Adriaan Veenhoven , Case Studies on Human Rights and Fundamental Freedoms : A World Survey : Volume 1 ( 1975 ) Page 244 Jump up ^ Decolonisation ,
Globalisation : Language - in - Education Policy and Practice , Peter W. Martin , p. 99 Jump up ^ Talbott , W.J. Which Rights Should be Universal ? , p. 40 .
Oxford University Press US , 2005 . ISBN 978 - 0 - 19 - 517347 - 5 Jump up ^ Abtahi , pp. 1 -- 38 . Jump up ^ Cited in Shabani , p.
</item 16>

<item 17>
Cyrus Cylinder
Neil MacGregor comments : Comparison by scholars in the British Museum with other similar texts , however , showed that rulers in ancient Iraq had been making
comparable declarations upon succeeding to the ( Babylonian ) throne for two millennia before Cyrus ( ... ) it is one of the museum 's tasks to resist the
narrowing of the object 's meaning and its appropriation to one political agenda . He cautions that while the Cylinder is `` clearly linked with the history of
Iran , '' it is `` in no real sense an Iranian document : it is part of a much larger history of the ancient Near East , of Mesopotamian kingship , and of the
Jewish diaspora . '' Some historians , as well as writers on human rights , have supported the interpretation of the Cyrus Cylinder as a human rights charter .
W.J. Talbott , an American philosopher , believes the concept of human rights is a 20th - century concept but describes Cyrus as `` perhaps the earliest known
advocate of religious tolerance '' and suggests that `` ideas that led to the development of human rights are not limited to one cultural tradition . ''
</item 17>

<item 18>
United States Bill of Rights
Several sought to protect individual personal rights by limiting various Constitutional powers of Congress . Like Washington , Madison urged Congress to keep
the revision to the Constitution `` a moderate one '' , limited to protecting individual rights . Madison was deeply read in the history of government and used
a range of sources in composing the amendments . The English Magna Carta of 1215 inspired the right to petition and to trial by jury , for example , while the
English Bill of Rights of 1689 provided an early precedent for the right to keep and bear arms ( although this applied only to Protestants ) and prohibited
cruel and unusual punishment . The greatest influence on Madison 's text , however , was existing state constitutions . Many of his amendments , including his
proposed new preamble , were based on the Virginia Declaration of Rights drafted by Anti-Federalist George Mason in 1776 . To reduce future opposition to
ratification , Madison also looked for recommendations shared by many states . He did provide one , however , that no state had requested : `` No state shall
violate the equal rights of conscience , or the freedom of the press , or the trial by jury in criminal cases . ''
</item 18>

<item 19>
Cyrus Cylinder
Cyrus Cylinder - wikipedia Cyrus Cylinder Jump to : navigation , search Cyrus Cylinder The Cyrus Cylinder , obverse and reverse sides Material Baked clay Size
22.5 centimetres ( 8.9 in ) x 10 centimetres ( 3.9 in ) ( maximum ) Writing Akkadian cuneiform script Created About 539 -- 538 BC Period / culture Achaemenid
Empire Discovered Babylon , Mesopotamia by Hormuzd Rassam in March 1879 Present location Room 52 , British Museum , London Identification BM 90920 Registration
1880 , 0617.1941 The Cyrus Cylinder ( Persian : استوانه کوروش ‎ , translit . Ostovane - ye Kūrosh ) or Cyrus Charter ( منشور کوروش Manshūre Kūrosh ) is an
ancient clay cylinder , now broken into several pieces , on which is written a declaration in Akkadian cuneiform script in the name of Persia 's Achaemenid king
Cyrus the Great .
</item 19>

<item 20>
Cyrus Cylinder
The German scholar Josef Wiesehöfer summarizes the widely held traditional view by noting that `` Many scholars have read into ( ... ) sentences ( from the text
of Cylinder ) a confirmation of the Old Testament passages about the steps taken by Cyrus towards the erection of the Jerusalem temple and the repatriation of
the Judaeans '' and this interpretation was , according to Wiesehöfer , for some scholars a strict belief `` that the instructions to this effect were actually
provided in these very formulations of the Cyrus Cylinder . '' Human rights ( edit ) The Cylinder gained new prominence in the late 1960s when the last Shah of
Iran called it `` the world 's first charter of human rights '' . The cylinder was a key symbol of the Shah 's political ideology and is still regarded by some
commentators as a charter of human rights , despite the disagreement of some historians and scholars .
</item 20>
=== END ITEM id=a885dd007da3202a ===

=== ITEM id=f6464bc9287e5b59 ===
Gold sentences and facts:
Sentence 0:  The album features a pair of duets with Waylon Jennings, one of which was the "There Ain't No Good Chain Gang" single; it was one of Cash's first collaborations with Jennings, and the two recorded songs together throughout the 1980s, including a separate album entitled "Heroes".
  Fact 0.0: The album features a pair of duets with Waylon Jennings.
  Fact 0.1: One of the duets with Waylon Jennings was the "There Ain't No Good Chain Gang" single.
  Fact 0.2: The duet "There Ain't No Good Chain Gang" was one of Johnny Cash's first collaborations with Waylon Jennings.
  Fact 0.3: Johnny Cash and Waylon Jennings recorded songs together throughout the 1980s.
  Fact 0.4: Johnny Cash and Waylon Jennings recorded a separate album entitled "Heroes".
Sentence 1:  Cash and Jennings would also work together as The Highwaymen with Willie Nelson and Kris Kristofferson.
  Fact 1.0: Johnny Cash and Waylon Jennings would also work together as The Highwaymen.
  Fact 1.1: The Highwaymen included Willie Nelson.
  Fact 1.2: The Highwaymen included Kris Kristofferson.
Sentence 2: The Highwaymen was a country music supergroup composed of four of the genre's biggest artists well known for their pioneering influence on the outlaw country subgenre: Johnny Cash, Waylon Jennings, Willie Nelson, and Kris Kristofferson.
  Fact 2.0: The Highwaymen was a country music supergroup.
  Fact 2.1: The Highwaymen was composed of four of the country music genre's biggest artists.
  Fact 2.2: The four artists were well known for their pioneering influence on the outlaw country subgenre.
  Fact 2.3: The Highwaymen members were Johnny Cash, Waylon Jennings, Willie Nelson, and Kris Kristofferson.
Sentence 3:  Active as a group between 1985 and 1995, these four artists recorded three major label albums as The Highwaymen: two on Columbia Records and one for Liberty Records.
  Fact 3.0: The Highwaymen was active as a group between 1985 and 1995.
  Fact 3.1: The Highwaymen recorded three major label albums.
  Fact 3.2: Two of The Highwaymen's major label albums were on Columbia Records.
  Fact 3.3: One of The Highwaymen's major label albums was for Liberty Records.

Retrieved items:
<item 1>
The Highwaymen (country supergroup)
The Highwaymen was a country music supergroup composed of four of the genre's biggest artists well known for their pioneering influence on the outlaw country
subgenre: Johnny Cash, Waylon Jennings, Willie Nelson, and Kris Kristofferson.

 Active as a group between 1985 and 1995, these four artists recorded three major label albums as The Highwaymen: two on Columbia Records and one for Liberty
Records.

 Their Columbia works produced three chart singles, including the number one "Highwayman" in 1985.
</item 1>

<item 2>
Lonesome Pine Fiddlers
The Lonesome Pine Fiddlers (1938- 1966) were an early bluegrass band which included such notable "first generation" bluegrass musicians as Ezra Cline, Bobby
Osborne, Paul Williams, Melvin Goins, Charlie Cline, Curly Ray Cline, Larry Richardson and for a short time Jimmy Martin.

 The group was started by Ezra Cline and Curly Ray Cline and was originally named "Cousin Ezra and the Lonesome Pine Fiddlers".

 The Clines came from a large family consisting of musically talented people.

 Ray and Charlie's father, Charlie, was a talented banjo player and the women in the family, Geraldine and Bobbi, were great singers.

 For reasons unknown, Bobbi and Geraldine never joined the band on the road but often joined in at home, especially when notable Country singers, such as Bill
Monroe, Lester Flatt and Earl Scruggs, and Hank Williams, came visiting.

 None of them ever had a music lesson yet excelled on every instrument they touched.
</item 2>

<item 3>
Leave Them Boys Alone
"Leave Them Boys Alone" is a song recorded by American country music artist Hank Williams Jr. with Waylon Jennings and Ernest Tubb.

 It was released in May 1983 as the second single from Williams' album "Strong Stuff".

 The song reached number 6 on the "Billboard" Hot Country Singles chart.

 It was written by Williams, Dean Dillon, Gary Stewart and Tanya Tucker.

 The song is notable for its combination of two singers associated with the outlaw movement with a country legend from the honky tonk days and golden age of the
Grand Ole Opry.

 Outlaw singers like Williams and Jennings saw themselves as taking country music back to its raw, honky tonk roots, and recording an up tempo song with Tubb
(who would never have received radio airplay in the late 1970s and early 80's) and reaching #6 was a slap in the face to the proponents of the country pop
sound.

 The lyrics of the song, much like Williams' "Family Tradition" echo the sentiment that the outlaw singers and their current escapades were predated by the hard
living honky tonkers of the 1950s such as Hank Williams, Sr.
</item 3>

<item 4>
Nashville Tribute Band
The Nashville Tribute Band is a Mormon music group founded by Jason Deere and Dan Truman, the pianist of the popular country group Diamond Rio.
</item 4>

<item 5>
Confederate Railroad
Confederate Railroad is an American country rock–Southern rock band founded in 1987 in Marietta, Georgia, by Danny Shirley (lead vocals, rhythm guitar), Michael
Lamb (lead guitar), Mark Dufresne (drums), Chris McDaniel (keyboards), Warren "Gates" Nichols (steel guitar) and Wayne Secrest (bass guitar).

 After serving as a backing band for outlaw country acts David Allan Coe and Johnny Paycheck, the band signed to a recording contract with Atlantic Records,
releasing their self-titled debut album that year.

 In the 1990s, they released four more albums for Atlantic.
</item 5>

<item 6>
Come from the Heart
"Come from the Heart" is a country music song written by Richard Leigh and Susanna Clark and published in 1987.

 It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and
released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
</item 6>

<item 7>
I Would Like to See You Again
I Would Like to See You Again is the 57th album by American country singer Johnny Cash, released on Columbia Records in 1978.

 The title track peaked at #12 on the singles chart, while "There Ain't No Good Chain Gang" reached #2; the album itself peaked at #23.

 The album features a pair of duets with Waylon Jennings, one of which was the "There Ain't No Good Chain Gang" single; it was one of Cash's first
collaborations with Jennings, and the two recorded songs together throughout the 1980s, including a separate album entitled "Heroes".

 Cash and Jennings would also work together as The Highwaymen with Willie Nelson and Kris Kristofferson.
</item 7>

<item 8>
Burn Your Playhouse Down – The Unreleased Duets
Burn Your Playhouse Down – The Unreleased Duets is the 60th and final studio album by American country music singer George Jones released on August 19, 2008 on
the Bandit Records label.

 It features duets never before released, including some that were cut from his 1994 duets album "The Bradley Barn Sessions".

 The only new recording in the collection is "You And Me And Time", a song Jones recorded with his daughter by Tammy Wynette, Georgette.

 A music video accompanied the song.

 The album features several duets with artist from outside the country music pantheon, including Mark Knopfler, Leon Russell, and Keith Richards.

 The album peaked at number 15 on the Billboard country albums chart.

 Of the album's title track, Andrew Meuller of "Uncut" opined in July 2013, "The segue from Richards trying to sing like Jones to Jones actually singing like
Jones is hilarious."
</item 8>

<item 9>
Lonesome Pine Fiddlers
In 1954, Charlie did a session, playing lead guitar, with the Stanley Brothers and also another one on RCA with the Fiddlers, although he was not otherwise
working with them at the time.

 He also worked briefly as a sideman with the Osborne Brothers, although he did not record with them.

 By 1958, Charlie (electric lead guitar) and his wife, Lee (electric bass), had rejoined Ezra and Curly Ray in the Lonesome Pine Fiddlers, who were
experimenting with a more modern sound and working a TV show in Huntington, West Virginia, in addition to daily radio in Pikeville.

 In his later years, Charlie was with the Stanley Brothers.

 Curly Ray also played with the Stanley Brothers at a different time as their fiddler.

 Curly Ray was one of the best fiddlers in Bluegrass.

 This most talented family of musicians were the best, surpassed by none.
</item 9>

<item 10>
Diamond Rio
Diamond Rio is an American country and Christian country music band.

 The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then
the Tennessee River Boys.

 It was founded by Matt Davenport, Danny Gregg, and Ty Herndon, the last of whom became a solo artist in the mid-1990s.

 After undergoing several membership changes in its initial years, the band has consisted of the same six members since 1989: Marty Roe (lead vocals, rhythm
guitar), Gene Johnson (mandolin, guitar, fiddle, tenor vocals), Jimmy Olander (lead guitar, Dobro, banjo), Brian Prout (drums), Dan Truman (keyboards, organ,
synthesizer), and Dana Williams (bass guitar, baritone vocals).
</item 10>

<item 11>
Leave Them Boys Alone
and Ernest Tubb, prior to the music being fairly taken over by the Nashville Sound in the 1960s.
</item 11>

<item 12>
Souther–Hillman–Furay Band
The Souther Hillman Furay Band (SHF) was a country rock supergroup led by singer-songwriters Richie Furay (Buffalo Springfield, Poco), Chris Hillman (The Byrds,
The Flying Burrito Brothers, Manassas), and J.D. Souther (Longbranch Pennywhistle, noted songwriter for Linda Ronstadt and the Eagles).

 The band recorded two albums during the 1970s before breaking up due to disagreements between the members.
</item 12>

<item 13>
Houston (Means I'm One Day Closer to You)
"Houston (Means I'm One Day Closer to You)" is a song written by Larry Gatlin and recorded by American country music group Larry Gatlin & the Gatlin Brothers
Band.

 It was released in September 1983 as the first single from the album ""Greatest Hits Vol.

 II"" then included to first track of ""Not Guilty"" (1984).

 "Houston (Means I'm One Day Closer to You)" was the group's third and last number one on the country chart.

 The single went to number one for two weeks and spent a total of fifteen weeks on the country chart.
</item 13>

<item 14>
The material covers country, country-rock, folk-rock and bluegrass artists and releases. Oak Ridge Boys’ 2009 *The Boys Are Back* marked a return to secular
country, led by a White Stripes cover. Richie Furay helped form Buffalo Springfield and Poco, later joining the Souther–Hillman–Furay Band; Poco’s debut
featured his “Pickin’ Up the Pieces.” Other subjects include Buffalo Springfield’s final album, the Lonesome Pine F
</item 14>

<item 15>
Cedric Myton (b. 1947, Jamaica), reggae singer, performed with Bell Stars, The Tartans (“Dance All Night,” 1969), and Royal Rasses, singing on and co-writing
*Humanity*. The Bill Jefferson Show features traditional country music in Virginia. Kentucky’s Renfro Valley Gatherin’ is among America’s oldest radio programs.
Progressive country arose in the early 1970s, blending country, rock, singer-songwriters, and count
</item 15>

<item 16>
The Closer You Get...
The Closer You Get... is the seventh studio album by country music band Alabama, released in 1983.

 All three singles from this album — "The Closer You Get", "Lady Down on Love" and "Dixieland Delight" — reached Number One on the Hot Country Songs charts in
1983.

 "She Put the Sad in All His Songs" was also recorded by Ronnie Dunn (who formed the duo Brooks & Dunn with Kix Brooks in 1991) and was released by him as a
single in 1983.
</item 16>

<item 17>
Danny Shirley
Danny Shirley (born August 12, 1956) is an American country music singer.

 He is best known as the lead singer of the country rock band Confederate Railroad, a role he has held since its formation in 1987.
</item 17>

<item 18>
Lonesome Pine Fiddlers
None of them ever had a music lesson yet excelled on every instrument they touched.

 Natives of the Gilbert Creek region of southern West Virginia, Cousin Ezra, along with brothers Ireland (Lazy Ned) and Curly Ray Cline, were part of the
original Lonesome Pine Fiddlers from about 1938, a group that worked on radio at WHIS Bluefield, West Virginia.

 During World War II, Ned was killed in action.

 When the Pine Fiddlers resumed regular daily broadcasts, Charlie, who played multiple instruments, joined them on a regular basis.

 Charlie returned to the Fiddlers briefly before becoming a member of Bill Monroe's Blue Grass Boys.

 During 1952-1955, Charlie worked off and on with Monroe, recording some 38 songs, all on Decca.

 It has been said that he played every instrument at one time or another in the Monroe group except mandolin.

 Charlie spent most of 1953 back with the Lonesome Pine Fiddlers working at WJR radio in Detroit.

 When Ezra brought the band to Pikeville, Kentucky, in November, Charlie rejoined Bill Monroe.
</item 18>

<item 19>
There Ain't No Good Chain Gang
"There Ain't No Good Chain Gang" is a song written by Hal Bynum and Dave Kirby, and recorded by American country music artists Johnny Cash and Waylon Jennings.

 It was released in May 1978 as the second single from the album "I Would Like to See You Again".

 The song reached #2 on the "Billboard" Hot Country Singles & Tracks chart.
</item 19>

<item 20>
Lonesome Pine Fiddlers
This most talented family of musicians were the best, surpassed by none.

 Finally, on October 1, 2009, The Lonesome Pine Fiddlers got their due when they were inducted into the International Bluegrass Hall of Fame at the Ryman
Theater (the original home of the Grand Ole Opry).

 Bobby Osborne, Melvin Goins and Paul Williams were there to receive the bands award.

 In the crowd of a sold out theater was the son of Ezra Cline, Scotty Ireland Cline, who recalled being in that same theater as a child sitting on stage and
watching the Fiddlers play.

 (At the time, the Opry had bleachers for family just off stage).

 The final act of the evening at the IBMA Awards was the playing of "Pain in my Heart" by Osborne, Goins and Williams along with a Song from the Dillards, who
were also inducted the same evening.
</item 20>
=== END ITEM id=f6464bc9287e5b59 ===

=== ITEM id=0ee9016e7da5e9e1 ===
Gold sentences and facts:
Sentence 0:  In Crash, there is no betting, as in Brag, but rather players aim to reach a total of 11 points, gained over successive deals.
  Fact 0.0: In Crash, there is no betting, unlike in Brag.
  Fact 0.1: In Crash, players aim to reach a total of 11 points.
  Fact 0.2: In Crash, the 11 points are gained over successive deals.
Sentence 1: Three-card brag is a 16th-century British card game, and the British national representative of the vying or "bluffing" family of gambling games.
  Fact 1.0: Three-card brag is a 16th-century British card game.
  Fact 1.1: Three-card brag is the British national representative of the vying or 'bluffing' family of gambling games.

Retrieved items:
<item 1>
Écarté
Écarté is a two-player card game originating from France, the word literally meaning "discarded".

 It is a trick-taking game, similar to whist, but with a special and eponymous discarding phase.

 It is closely related to Euchre, a card game played mainly in the United States.

 Écarté was popular in the 19th century, but is now rarely played.
</item 1>

<item 2>
Diplomacy (game)
Diplomacy is a strategic board game created by Allan B. Calhamer in 1954 and released commercially in 1959.

 Its main distinctions from most board wargames are its negotiation phases (players spend much of their time forming and betraying alliances with other players
and forming beneficial strategies) and the absence of dice and other game elements that produce random effects.

 Set in Europe before the beginning of World War I, "Diplomacy" is played by two to seven players, each controlling the armed forces of a major European power
(or, with fewer players, multiple powers).

 Each player aims to move his or her few starting units and defeat those of others to win possession of a majority of strategic cities and provinces marked as
"supply centers" on the map; these supply centers allow players who control them to produce more units.
</item 2>

<item 3>
Three card brag
Three-card brag is a 16th-century British card game, and the British national representative of the vying or "bluffing" family of gambling games.

 Brag is a direct descendant of the Elizabethan game of Primero and one of the several ancestors to poker, just varying in betting style and hand rankings.
</item 3>

<item 4>
Triomphe
Triomphe (French for triumph) is a card game dating from the late 15th century.

 It most likely originated in France or Spain (as triunfo) and later spread to the rest of Europe.

 When the game arrived in Italy, it shared a similar name with the pre-existing game and deck known as "trionfi" (tarot).

 While trionfi has a fifth suit that acts as permanent trumps, triomphe randomly selects one of the existing four suits as trumps.

 Another common feature of this game is the robbing of the stock.

 Triomphe became so popular that during the 16th century the earlier game of trionfi was gradually renamed tarocchi, tarot, or tarock.

 This game is the origin of the English word "trump" and is the ancestor of many trick-taking games like Euchre (via Écarté) and Whist (via Ruff and Honours).
</item 4>

<item 5>
Alhambra (board game)
Alhambra (German: Der Palast von Alhambra , literally "The Palace of the Alhambra") is a 2003 tile-based German-style board game designed by Dirk Henn.

 It was originally published in Germany by Queen Games in a language-interdependent version; an English-specific version was released in North America by the
now-defunct Überplay.

 The game is an Arabian-themed update, set during the construction of the Alhambra palace in 14th century Granada, of the 1998 stock trading board game "Stimmt
So!"

, which in turn was an update of the 1992 mafia influence board game "Al Capone"; the original version was subsequently released as "".
</item 5>

<item 6>
Gleek (card game)
Gleek is an English card game for three persons.

 It is played with a 44-card pack and was popular from the 16th century through the 18th century.
</item 6>

<item 7>
Sher-bakar
Sher-bakar is a two-player abstract strategy board game from Punjab, India.

 It is a hunt game.

 It uses an Alquerque board, and therefore, Sher-bakar is specifically a tiger hunt game (or tiger game).

 There are two tigers attempting to elude and capture as many of the other player's pieces which in other hunt games in this part of the world is often referred
to as a goat, cows, lamb, or men.

 An interesting and uncommon feature in this game is that the goats, cows, lamb, or men are piled up on four points of the board at the beginning of the game.

 Piling up pieces is an unusual feature in hunt games or any board game in general.

 The only other hunt game that uses this feature is Bagh bandi, a game closely related to Sher-bakar.

 Hereinforth, the white pieces will be referred to as goats.
</item 7>

<item 8>
Egyptian Ratscrew
Egyptian Ratscrew (also known as Egyptian Ratkiller, Egyptian War, and by other names) is a card game of the matching family of games.

 The game is similar to the 19th century British card game Beggar-My-Neighbour, with the added concept of "slapping" cards when certain combinations are played,
similar to and perhaps borrowed from Slapjack.
</item 8>

<item 9>
Simultaneous action selection
Simultaneous action selection, or SAS, is a game mechanic that occurs when players of a game take action (such as moving their pieces) at the same time.

 An example of a game that uses this type of movement is the game Diplomacy.

 Typically, a "secret yet binding" method of committing to one's move is necessary, so that as players' moves are revealed and implemented, others do not change
their moves in light of the new information.

 Thus, in Diplomacy, players write down their moves and then reveal them simultaneously.

 Because no player gets the first move, this potentially arbitrary source of advantage is not present.

 It is also possible for simultaneous movement games to proceed relatively quickly, because players are acting at the same time, rather than waiting for their
turn.

 Simultaneous action selection is easily implemented in card games such as Apples to Apples in which players simply select cards and throw them face-down into
the center.
</item 9>

<item 10>
TriBond
TriBond is a board game that has sold over 3 million copies in 14 countries since its release in 1990.

 It requires players to determine a common bond between three subjects.

 It follows in the tradition of "Trivial Pursuit", "Outburst" and other adult boardgames that require a wide range of knowledge but "TriBond" requires some
problem solving ability as well.
</item 10>

<item 11>
Quadrille (card game)
Quadrille is a card game that was popular in the 18th century.

 A variant of the Spanish card game Ombre, it is played by four players in pairs, with a deck of 40 cards (the 8's, 9's and 10's being removed).

 By the end of the 19th century, the card game had fallen out of fashion.
</item 11>

<item 12>
Uncle Wiggily (board game)
Uncle Wiggily Game is a track board game based on a character in a series of children's books by American writer Howard Roger Garis.

 The game is of the "racing" variety in the style of the European "Goose Game".

 Players advance along the track from Uncle Wiggily's Bungalow to Dr. Possum's House.

 There is no optimal strategy involved as play entirely rests upon a random drawing of the cards.

 The game was first published by Milton Bradley in 1916 and has seen several editions with minor modifications over the years.

 "Uncle Wiggily" remains one of the first and favorite games of childhood, and, with "Candy Land", is considered a classic juvenile American board game.
</item 12>

<item 13>
Treehouse (game)
Treehouse is a game in which players try to get their configuration of Icehouse pieces to match the central configuration, shared by all players.

 The rolling of the special "Treehouse Die" tells the player what kind of move to make to change his own or the central configuration, and then he does so to
best move towards the goal.
</item 13>

<item 14>
Can't Stop (board game)
Can't Stop is a board game designed by Sid Sackson originally published by Parker Brothers in 1980, and was long out of print in the United States.

 It was reprinted by Face 2 Face Games in 2007.

 An iOS version was developed by Playdek and released in 2012.

 The goal of the game is to "claim" (get to the top of) three of the columns before any of the other players can.

 But the more that the player risks rolling the dice during a turn, the greater the risk of losing the advances made during that turn.
</item 14>

<item 15>
Ombre
The historical importance of Ombre in the field of playing cards is the fact that it was the first card game in which a trump suit was established by bidding
rather than by the random process of turning the first card of the stock.

 This game developed from Triunfo, though it was from L'Hombre that the idea of bidding was adopted into other card games such as Skat, and Tarot, which owes
Hombre a good portion of its betting system as well.

 The game continued to be in vogue almost in every corner of Europe from the late 17th through the 18th centuries.
</item 15>

<item 16>
Put (card game)
Put is an English tavern trick-taking card game first recorded in the 16th century and later castigated by 17th century moralists as one of ill repute.

 It belongs to a very ancient family of card games and clearly relates to a group known as Trut, "Truque", also "Tru", and the South American game Truco.

 Its more elaborate version is the Spanish game of Truc, which is still much played in many parts of Southern France and Spain.
</item 16>

<item 17>
Tapp-Tarock
Tapp-Tarock (Viennese Tappen) is a three-player tarot card game which uses the 54-card Industrie und Glück deck.

 This is an introductory game for more complex tarock games like Cego or Königrufen.

 During the interwar period, it was the preferred card game of Viennese coffee houses.

 Even today Tapp-Tarock is played sporadically.

 The exact date when it appeared is not possible to identify, but it is likely to have been developed in Austria in the early 19th century.

 The oldest version was narrated in 1821.
</item 17>

<item 18>
Attack! (board game)
Attack!

 is a board game created by Glenn Drover and published by Eagle Games in 2003.

 It is a light war game that is midway between "Risk" and "Axis and Allies" in complexity.

 The game is loosely set in the 1930s and includes plastic pieces featuring tanks, planes, infantry, and artillery.

 "Attack!"

 won the Origins Award for "Best Historical Game 2003".
</item 18>

<item 19>
Kolejka (game)
Kolejka ( ; Polish for "queue" or "line (of people)") is a board game designed by Karol Madaj and launched in February 2011 by Poland's Institute of National
Remembrance.

 It was designed to teach young generations about the hardships under communism (1945–1989), particularly the difficulty of acquiring consumer goods in the
shortage economy.

 The game has been described as inspired by "Monopoly".
</item 19>

<item 20>
Crash (card game)
Crash is a British card game extension of Nine-card Brag.

 In Crash, there is no betting, as in Brag, but rather players aim to reach a total of 11 points, gained over successive deals.
</item 20>
=== END ITEM id=0ee9016e7da5e9e1 ===

=== ITEM id=cfa5281a74c690d8 ===
Gold sentences and facts:
Sentence 0: Sport Men Women Total Cross-country skiing 0 Total 0
  Fact 0.0: The table has columns for Sport, Men, Women and Total.
  Fact 0.1: The table lists Cross-country skiing as a sport.
  Fact 0.2: The table lists a total of 0 for Cross-country skiing.
  Fact 0.3: The table lists a grand total of 0.
Sentence 1: Bermuda competed at the 2018 Winter Olympics in Pyeongchang , South Korea , from 9 to 25 February 2018 , with one competitor . This was the nation sixth appearance in the Winter Olympics .
  Fact 1.0: Bermuda competed at the 2018 Winter Olympics.
  Fact 1.1: The 2018 Winter Olympics were held in Pyeongchang, South Korea.
  Fact 1.2: Bermuda competed from 9 to 25 February 2018.
  Fact 1.3: Bermuda had one competitor at the 2018 Winter Olympics.
  Fact 1.4: The 2018 Winter Olympics was Bermuda's sixth appearance in the Winter Olympics.

Retrieved items:
<item 1>
2018 Winter Olympics
Numbers in parentheses indicate the number of medal events contested in each sports discipline . Alpine skiing ( 11 ) ( details ) Biathlon ( 11 ) ( details )
Bobsleigh ( 3 ) ( details ) Cross-country skiing ( 12 ) ( details ) Curling ( 3 ) ( details ) Figure skating ( 5 ) ( details ) Freestyle skiing ( 10 ) ( details
) Ice hockey ( 2 ) ( details ) Luge ( 4 ) ( details ) Nordic combined ( 3 ) ( details ) Short track speed skating ( 8 ) ( details ) Skeleton ( 2 ) ( details )
Ski jumping ( 4 ) ( details ) Snowboarding ( 10 ) ( details ) Speed skating ( 14 ) ( details ) Participating national Olympic committees ( edit ) A total of 90
teams have qualified at least one athlete so far ( 89 nations , and the delegation from Russia which will compete under the IOC flag ) . Ecuador , Eritrea ,
Kosovo , Malaysia , and Singapore are scheduled to make their Winter Olympics debut if they decide to participate .
</item 1>

<item 2>
Figure skating at the 2018 Winter Olympics – Ladies' singles
24 quotas were handed out during the 2017 World Figure Skating Championships and the remaining six were given out at the 2017 CS Nebelhorn Trophy . Each country
decided the entry of its teams , and athletes winning the quota were not necessarily granted the right to compete . All athletes competing must have met the
minimum total elements score , which does not include component scores . For the short program this was 20.00 and the free skate 36.00 . Schedule ( edit ) All
times are ( UTC + 9 ) . Date Time Round 21 February 10 : 00 Short program 23 February 10 : 00 Free skating Results ( edit ) Short program ( edit ) The short
program was held on 21 February . Pl . Name Nation TSS TES PCS SS TR PE CH IN Ded StN Alina Zagitova Olympic Athletes from Russia 82.92 WR 45.30 37.62 9.36 9.18
9.64 9.43 9.43 0.00 28 Evgenia Medvedeva Olympic Athletes from Russia 81.61 43.
</item 2>

<item 3>
The 2018 Winter Olympics took place in PyeongChang, South Korea, February 9–25, with 102 events across 15 disciplines. New events included snowboard big air and
mixed-team competitions. North Korean athletes participated after negotiations; eligible Russians competed neutrally as Olympic Athletes from Russia following
doping sanctions, while NHL players stayed away. Alina Zagitova won women’s figure skating gold. Bermuda’s sole athlete, Tucker Murphy, finished 104th in
cross-country
</item 3>

<item 4>
Bermuda at the 2018 Winter Olympics
Nations at the 2018 Winter Olympics in Pyeongchang , South Korea Africa Eritrea Ghana Kenya Madagascar Morocco Nigeria South Africa Togo Americas Argentina
Bermuda Bolivia Brazil Canada Chile Colombia Ecuador Jamaica Mexico Puerto Rico United States Asia China East Timor Hong Kong India Iran Japan Kazakhstan
Kyrgyzstan Lebanon Malaysia Mongolia North Korea Pakistan Philippines Singapore South Korea Chinese Taipei Thailand Uzbekistan Europe Albania Andorra Armenia
Austria Azerbaijan Belarus Belgium Bosnia and Herzegovina Bulgaria Croatia Cyprus Czech Republic Denmark Estonia Finland France Georgia Germany Great Britain
Greece Hungary Iceland Ireland Israel Italy Kosovo Latvia Liechtenstein Lithuania Luxembourg Macedonia Malta Moldova Monaco Montenegro Netherlands Norway Poland
Portugal Romania San Marino Serbia Slovakia Slovenia Spain Sweden Switzerland Turkey Ukraine Oceania Australia New Zealand Tonga Other Korea Olympic Athletes
from Russia Bermuda at the Olympics Summer Olympic Games 1936 1948 1952 1956 1960 1964 1968 1972 1976 1980 1984 1992 2000 2008 2012 2016 Winter Olympic Games
1992 1994 1998 2002 2006 2014 2018 Bermuda did not participate in 1980 due to a boycott .
</item 4>

<item 5>
Bermuda sent one athlete, Tucker Murphy, to the 2018 Winter Olympics in PyeongChang, South Korea, held February 9–25. Competing in cross-country skiing, Murphy
also served as flag bearer. The Games marked Bermuda’s sixth Winter Olympics appearance; the country won no medals.
</item 5>

<item 6>
Bermuda at the 2018 Winter Olympics
Sport Men Women Total Cross-country skiing 0 Total 0 Cross-country Skiing ( edit ) Main articles : Cross-country skiing at the 2018 Winter Olympics and
Cross-country skiing at the 2018 Winter Olympics -- Qualification Bermuda qualified one male athlete , Tucker Murphy . Murphy will be making his third straight
appearance at the Winter Olympics . Distance Athlete Event Final Time Deficit Rank Tucker Murphy Men 's 15 km freestyle 43 : 05.7 + 9 : 21.8 104 See also ( edit
) Bermuda at the 2018 Commonwealth Games References ( edit ) Jump up ^ `` Opening Ceremony Flagbearers - Olympic Winter Games , PyeongChang 2018 '' ( PDF ) .
olympic.org . International Olympic Committee ( IOC ) . 9 February 2018 . Retrieved 10 February 2018 . Jump up ^ `` Cross-country Skiing Quota List for Olympic
Games 2018 '' . www.data.fis-ski.com/ . International Ski Federation ( FIS ) . 12 December 2017 . Retrieved 16 December 2017 .
</item 6>

<item 7>
Bermuda at the 2018 Winter Olympics
12 December 2017 . Retrieved 16 December 2017 . Jump up ^ `` Tucker Murphy Competes In Skiing In Iceland '' . Bernews. Hamilton , Bermuda . 14 May 2017 .
Retrieved 16 December 2017 .
</item 7>

<item 8>
The source is a Wikipedia page titled “Bermuda at the 2018 Winter Olympics,” categorized under nations at the 2018 Games, Bermuda’s Winter Olympics
participation, and 2018 in Bermuda. It was last edited on 27 February 2018 and is available under the Creative Commons Attribution-ShareAlike License. The
supplied text contains no details about Bermuda’s athletes or results.
</item 8>

<item 9>
2018 Winter Olympics
North Korean athletes will be allowed to cross the DMZ into South Korea since two North Korean figure skaters qualified . North Korea agreed in negotiations
with South Korea to send the qualified athletes for the Winter Olympics . Russia 's status remained unclear due to the state - sponsored doping scandal . On 5
December 2017 it was announced that the Russian Olympic Committee was suspended effective immediately . Individual athletes who qualified and can demonstrate
they have complied with the IOC 's doping regulations will be allowed to compete as `` Olympic Athletes from Russia , '' ( OAR ) under a neutral flag and with
the Olympic anthem played in any ceremony . ( hide ) Participating National Olympic Committees Albania Andorra Argentina Armenia Australia Austria Azerbaijan
Belarus Belgium Bermuda Bolivia Bosnia and Herzegovina Brazil Bulgaria Canada Chile China Colombia Croatia Cyprus Czech Republic Denmark Dominica Ecuador
Eritrea Estonia Finland France Georgia Germany Great Britain Greece Hong Kong Hungary Iceland India Iran Ireland Israel Italy Japan Kazakhstan Kenya Kosovo
Kyrgyzstan Latvia Lebanon Liechtenstein Lithuania Luxembourg Macedonia Madagascar Malaysia Malta Mexico Moldova Monaco Mongolia Montenegro Morocco Netherlands
New Zealand North Korea Norway Olympic Athletes from Russia Pakistan Peru Philippines Poland Portugal Puerto Rico Romania San Marino Serbia Singapore Slovakia
Slovenia South Africa South Korea ( host ) Spain Sweden
</item 9>

<item 10>
Dancing on Ice
Montreal 1976 ) Matthew Gonzalez 10.0 , 9.0 , 9.5 = 28.5 Silver ( 2nd place ) Pippa Wilson MBE Sailing Gold , Yngling sailing ( Beijing 2008 ) Mark Hanretty 9.0
, 9.5 , 9.5 = 28.0 Bronze ( 3rd place ) Gail Emms MBE Badminton Silver , Mixed Doubles ( Athens 2004 ) Łukasz Różycki 9.0 , 9.0 , 9.5 = 27.5 Eliminated Colin
Jackson CBE Hurdling , Sprinting Silver , 110m Hurdles ( Seoul Olympics 1988 ) Frankie Poultney 9.0 , 8.5 , 9.0 = 26.5 Eliminated Jamie Baulch Sprinting Silver
, 4 × 400 m relay ( Atlanta 1996 ) Maria Filippov 8.5 , 8.5 , 9.0 = 26.
</item 10>

<item 11>
Bermuda sent one athlete, cross-country skier Tucker Murphy, to the 2018 Winter Olympics. Making his third consecutive Olympic appearance, Murphy competed in
the men’s 15 km freestyle, finishing 104th in 43:05.7, 9:21.8 behind the winner. Bermuda won no medals.
</item 11>

<item 12>
2018 Winter Olympics
Moritz 1952 Oslo 1956 Cortina d'Ampezzo 1960 Squaw Valley 1964 Innsbruck 1968 Grenoble 1972 Sapporo 1976 Innsbruck 1980 Lake Placid 1984 Sarajevo 1988 Calgary
1992 Albertville 1994 Lillehammer 1998 Nagano 2002 Salt Lake City 2006 Turin 2010 Vancouver 2014 Sochi 2018 Pyeongchang 2022 Beijing 2026 TBD 2030 TBD Ancient
Olympic Games Intercalated Games 1906 Paralympic Games Youth Olympic Games Events at the 2018 Winter Olympics ( PyeongChang , South Korea ) Alpine skiing
Biathlon Bobsleigh Cross-country skiing Curling Figure skating Freestyle skiing Ice hockey men women Luge Nordic combined Short track speed skating Skeleton Ski
jumping Snowboarding Speed skating Nations at the 2018 Winter Olympics in Pyeongchang , South Korea Africa Eritrea Kenya Madagascar Morocco South Africa Togo
Americas Argentina Bermuda Bolivia Brazil Canada Chile Colombia Dominica Ecuador Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan
Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia
</item 12>

<item 13>
Bermuda at the 2018 Winter Olympics
Bermuda at the 2018 Winter Olympics - wikipedia Bermuda at the 2018 Winter Olympics Jump to : navigation , search Bermuda at the 2018 Winter Olympics Flag of
Bermuda IOC code BER NOC Bermuda Olympic Association Website www.olympics.bm in Pyeongchang , South Korea 9 -- 25 February 2018 Competitors 1 in 1 sport Flag
bearer Tucker Murphy Medals Gold 0 Silver 0 Bronze 0 Total 0 Winter Olympics appearances ( overview ) 1992 1994 1998 2002 2006 2014 2018 Bermuda competed at the
2018 Winter Olympics in Pyeongchang , South Korea , from 9 to 25 February 2018 , with one competitor . This was the nation sixth appearance in the Winter
Olympics . Contents ( hide ) 1 Competitors 2 Cross-country skiing 3 See also 4 References Competitors ( edit ) The following is the list of number of
competitors participating in the delegation per sport .
</item 13>

<item 14>
2018 Winter Olympics
( тарашкевіца ) ‎ Български Bosanski Català Čeština Dansk Deutsch Eesti Ελληνικά Español Euskara فارسی Français Gaeilge 한국어 Հայերեն Hrvatski Bahasa Indonesia
Íslenska Italiano עברית ქართული Қазақша Коми Кыргызча Latviešu Lietuvių Limburgs Magyar Македонски मराठी Bahasa Melayu Монгол Nederlands 日本 語 Norsk Norsk
nynorsk Олык марий Polski Português Română Русский Саха тыла Scots Simple English Slovenčina Slovenščina Српски / srpski Suomi Svenska Татарча / tatarça ไทย
Türkçe
</item 14>

<item 15>
The 2018 Winter Olympics featured 102 events across 15 sports. Gangneung Olympic Park hosted men’s hockey, curling, speed skating, short track, and figure
skating; Kwandong Hockey Centre hosted women’s hockey. Four new disciplines were added: snowboard big air, mixed doubles curling, mass-start speed skating, and
mixed-team alpine skiing. The NHL did not pause its season or release players for men’s hockey, citing a dispute over insurance costs.
</item 15>

<item 16>
2018 Winter Olympics
Mexico Peru Puerto Rico United States Asia China Hong Kong India Iran Japan Kazakhstan Kyrgyzstan Lebanon Malaysia Mongolia North Korea Pakistan Philippines
Singapore South Korea Chinese Taipei Thailand Timor - Leste Uzbekistan Europe Albania Andorra Armenia Austria Azerbaijan Belarus Belgium Bosnia and Herzegovina
Bulgaria Croatia Cyprus Czech Republic Denmark Estonia Finland France Georgia Germany Great Britain Greece Hungary Iceland Ireland Israel Italy Kosovo Latvia
Liechtenstein Lithuania Luxembourg Macedonia Malta Moldova Monaco Montenegro Netherlands Norway Poland Portugal Romania San Marino Serbia Slovakia Slovenia
Spain Sweden Switzerland Turkey Ukraine Oceania Australia New Zealand Other Olympic Athletes from Russia Venues of the 2018 Winter Olympics Pyeongchang Mountain
Cluster Alpensia Biathlon Centre Cross-Country Centre Ski Jumping Centre Convention Centre IBC Alpensia Sliding Centre Yongpyong Alpine Centre Pyeongchang
Olympic Stadium Pyeongchang Olympic Village Bokwang Phoenix Park Stand - alone venues : Jeongseon Alpine Centre Phoenix Snow Park Gangneung Coastal Cluster
Gangneung Olympic Park Gangneung Curling Centre Gangneung Hockey Centre Gangneung Ice Arena Gangneung Oval Kwandong Hockey Centre Gangneung Olympic Village
Italics indicate non-competition venues .
</item 16>

<item 17>
2018 Winter Olympics
Poland Portugal Puerto Rico Romania San Marino Serbia Singapore Slovakia Slovenia South Africa South Korea ( host ) Spain Sweden Switzerland Chinese Taipei
Thailand Timor - Leste Togo Turkey Ukraine United States Uzbekistan Calendar ( edit ) All dates are KST ( UTC + 9 ) OC Opening ceremony Event competitions Event
finals EG Exhibition gala CC Closing ceremony February 8th Thu 9th Fri 10th Sat 11th Sun 12th Mon 13th Tue 14th Wed 15th Thu 16th Fri 17th Sat 18th Sun 19th Mon
20th Tue 21st Wed 22nd Thu 23rd Fri 24th Sat 25th Sun Events Ceremonies OC CC N / A Alpine skiing 11 Biathlon 11 Bobsleigh Cross country skiing 12 Curling
Figure skating EG 5 Freestyle skiing 10 Ice hockey Luge Nordic combined Short track speed skating 8 Skeleton Ski jumping Snowboarding 10 Speed skating 14 Total
events 5 7 8 8 6 7 5 9 6 5 7 8 6 8 102 Cumulative total 5 12 20 28 34 41 46 55
</item 17>

<item 18>
Bermuda was listed among nations at the 2018 Winter Olympics in Pyeongchang, South Korea. Its Winter Olympic appearances were in 1992, 1994, 1998, 2002, 2006,
2014 and 2018. Bermuda also competed in Summer Olympics from 1936 through 2016, with several gaps, and did not participate in 1980 because of the boycott.
</item 18>

<item 19>
Bermuda at the 2018 Winter Olympics
Retrieved from `` https://en.wikipedia.org/w/index.php?title=Bermuda_at_the_2018_Winter_Olympics&oldid=827912272 '' Categories : Nations at the 2018 Winter
Olympics Bermuda at the Winter Olympics by year 2018 in Bermuda Hidden categories : Use dmy dates from February 2018 Use British English from February 2018 Talk
Contents About Wikipedia Azərbaycanca Dansk Deutsch Eesti Español Français 한국어 हिन्दी Italiano Nederlands 日本 語 Norsk Polski Português Русский Suomi Svenska
Українська 中文 10 more Edit links This page was last edited on 27 February 2018 , at 13 : 44 . Text is available under the Creative Commons Attribution -
ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark
of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 19>

<item 20>
2018 Winter Olympics
The Gangneung Olympic Park will include the following four venues : Gangneung Hockey Centre -- ice hockey ( men competition ) Gangneung Curling Centre --
curling Gangneung Oval -- speed skating Gangneung Ice Arena -- short track speed skating and figure skating In addition , a stand - alone venue is located on
the grounds of Catholic Kwandong University : Kwandong Hockey Centre -- ice hockey ( women competition ) Sports ( edit ) The 2018 Winter Olympics will feature
102 events in 15 sports . Four new disciplines in existing sports will be introduced in Pyeongchang , including big air snowboarding , mixed doubles curling ,
mass start speed skating , and mixed team alpine skiing . For the first time since 1998 , the National Hockey League will not provide accommodations ( including
a break in the season for all teams during the Olympics ) to allow its players to participate in the men 's ice hockey tournament . The NHL 's decision stemmed
from their demands that the IOC cover the cost of insuring the NHL players who participate in the Games .
</item 20>
=== END ITEM id=cfa5281a74c690d8 ===
