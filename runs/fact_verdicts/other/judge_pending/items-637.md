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

=== ITEM id=aabd914740f3b2c4 ===
Gold sentences and facts:
Sentence 0: The University of Delaware (colloquially "UD") is the largest university in Delaware.
  Fact 0.0: The University of Delaware is colloquially called 'UD'.
  Fact 0.1: The University of Delaware is the largest university in Delaware.
Sentence 1: The University of Debrecen (Hungarian: "Debreceni Egyetem" ) is a university located in Debrecen, Hungary.
  Fact 1.0: The University of Debrecen's Hungarian name is 'Debreceni Egyetem'.
  Fact 1.1: The University of Debrecen is a university.
  Fact 1.2: The University of Debrecen is located in Debrecen, Hungary.

Retrieved items:
<item 1>
University of Delaware
The University of Delaware (colloquially "UD") is the largest university in Delaware.

 The main campus is in Newark, with satellite campuses in Dover, Wilmington, Lewes, and Georgetown.

 It is considered a large institution with approximately 18,500 undergraduate and 4,500 graduate students. UD is a privately governed university which receives
public funding for being a land-grant, sea-grant, space-grant and urban-grant state-supported research institution.
</item 1>

<item 2>
Commonwealth System of Higher Education
The Commonwealth System of Higher Education is a statutory designation by the Commonwealth of Pennsylvania that confers "state-related" status on four
universities located within the state.

 The designation establishes the schools as an "instrumentality of the commonwealth" and provides each university with annual, non-preferred financial
appropriations in exchange offering tuition discounts to students that are residents of Pennsylvania and a minority state-representation on each school's board
of trustees.

 Legally, however, the universities remain separate and private entities, operating under their own charters, governed by independent boards of trustees, and
with its assets under their own ownership and control thereby retaining much of the freedom and individuality of private institutions, both administratively and
academically.

 It is the only public-private hybrid system of higher education in the United States that is so construed, although Cornell University, the University of
Delaware, and Rutgers University represent alternative types of public-private university hybrids.
</item 2>

<item 3>
Albanian University in Berat
The University of Berat is a private institution, independent and secular Higher Education, which operates the state fee.

 Licensed by the Council of Ministers, no. 697 dated 18.06.2009, he opened the doors in the academic year 2009- 2010, offering programs in two faculties:
Faculty of Social Sciences Programs in Science Teaching Legal, Political Science and Psychology General Administration and the Faculty of Economics with
Learning programs in Banking and Finance-Business Administration.

 During the first academic year, about 1,000 students attended studies.

 A year later, this new institution offering undergraduate degrees in study programs: Preschool Teacher Education, Primary Education Teacher, English Language,
Nursing, Engineering Computer and Information Technology, thus finalizing the 2010-2011 academic year with the opening of two new faculties: Faculty of Medical
Sciences and the Faculty of Architecture and Inxhinierive.

 Academic Year 2010-2011 finds the University Berat with about 2600 students in the first cycle of study.

 Since the first year of its inception, the institution pointed at the center of academic life, the promotion of intellectual product and melting learning and
research.
</item 3>

<item 4>
College Park, Delaware
College Park is an unincorporated community in New Castle County, Delaware, United States.

 College Park is located along Delaware Route 896 southwest of Newark.
</item 4>

<item 5>
University of Debrecen
The University of Debrecen (Hungarian: "Debreceni Egyetem" ) is a university located in Debrecen, Hungary.

 It is the oldest continuously operating institution of higher education in Hungary (since 1538).

 The university has a well established programme in the English language for international students, particularly in the Medical field, which first established
education in English in 1986.

 There are nearly 4000 international students studying at the university.
</item 5>

<item 6>
Pike Creek, Delaware
Pike Creek is a census-designated place (CDP) in New Castle County, Delaware and is part of the Philadelphia-Camden-Wilmington, PA-NJ-DE-MD Metropolitan
statistical area.

 In 2007, CNN's Money Magazine ranked Pike Creek on its list of the 100 Best Places to Live in the United States.

 Pike Creek was the only community in Delaware to appear on the list.

 The population was 7,898 at the 2010 census.

 Local attractions include Middle Run Natural Area, White Clay Creek State Park, Carousel Farm Park & Equestrian Center, Golf and Restaurants.

 Pike Creek is approximately 5 miles from downtown Newark, Delaware which contains the University of Delaware.

 Pike Creek is connected to the University of Delaware campus and the Newark, Delaware downtown area by several bike trails.

 Pike Creek is approximately 10 miles west of the state's largest city, Wilmington, Delaware which is a national financial center.

 Chester County, Pennsylvania is located approximately 2 miles west of Pike Creek.
</item 6>

<item 7>
Albanian University in Berat
Through presentations, research and exchange, the University directs and encourages the identification and development of projects that will once again
consolidate its primary purpose, scientific development, and research toward better quality.
</item 7>

<item 8>
Ellendale, Delaware
Ellendale is a town in Sussex County, Delaware, United States.

 The population was 381 at the 2010 census, an increase of 16.5% since 2000.

 It is part of the Salisbury, Maryland-Delaware Metropolitan Statistical Area.

 Ellendale is the "Gateway to Delaware's Resort Beaches" because it is the town located on U.S. Highway 113, the resort area's westernmost border, and Delaware
Route 16, the resort area's northernmost border with the eastern border being the Delaware Bay and Atlantic Ocean and the southern border being the state line
with Maryland.

 Ellendale is home to the Philadelphia Bible College and the Harbor Christian Academy.
</item 8>

<item 9>
Dehradun
Dehradun ( ) or Dehra Dun is the capital city of Uttarakhand, a state in the northern part of India.

 Located in the Garhwal region, it lies 236 km north of India's capital New Delhi and is one of the "Counter Magnets" of the National Capital Region (NCR) being
developed as an alternative centre of growth to help ease the migration and population explosion in the Delhi metropolitan area and creation highways to
establish a smart city at Dehradun.
</item 9>

<item 10>
University of Arizona
The University of Arizona (also referred to as U of A, UA, or Arizona) is a public research university in Tucson, Arizona, United States.

 Founded in 1885, the UA was the first university in the Arizona Territory.

 The university operates two medical schools (University of Arizona College of Medicine - Tucson and the University of Arizona College of Medicine - Phoenix)
and is affiliated with the region's only academic medical centers (Banner - University Medical Center Tucson and Banner - University Medical Center Phoenix).

 The university is also home to the James E. Rogers College of Law and numerous other nationally ranked graduate and professional schools.

 During the 2016–2017 academic year, there was a total enrollment of 43,625 students, including 34,072 undergraduates The University of Arizona is governed by
the Arizona Board of Regents.

 The University of Arizona is one of the elected members of the Association of American Universities (an organization of North America's premier research
institutions) and is the only representative from the state of Arizona to this group.
</item 10>

<item 11>
University of Copenhagen
The University of Copenhagen (UCPH) (Danish: "Københavns Universitet" ) is the oldest university and research institution in Denmark.

 Founded in 1479 as a studium generale, it is the second oldest institution for higher education in Scandinavia after Uppsala University (1477).

 The university has 23,473 undergraduate students, 17,398 postgraduate students, 2,968 doctoral students and over 9,000 employees.

 The university has four campuses located in and around Copenhagen, with the headquarters located in central Copenhagen.

 Most courses are taught in Danish; however, many courses are also offered in English and a few in German.

 The university has several thousands of foreign students, about half of whom come from Nordic countries.
</item 11>

<item 12>
University of Delaware Botanic Gardens
The University of Delaware Botanic Gardens are botanical gardens and an arboretum located on the campus of the University of Delaware, in Newark, Delaware,
United States.

 The gardens are open to the public without charge.
</item 12>

<item 13>
John D. Odegard School of Aerospace Sciences
The John D. Odegard School of Aerospace Sciences (UND Aerospace) is a multidisciplinary college within the University of North Dakota (UND) in Grand Forks,
North Dakota.

 The school was formed in 1968.

 The majority of the school's fleet of over 120 aircraft is based at nearby Grand Forks International Airport and is the largest fleet of civilian flight
training aircraft in North America.

 UND Aerospace also operates flight training centers in Crookston, Minnesota, and Phoenix, Arizona.

 Today, the school has many aerospace-related programs including commercial aviation (fixed wing and rotorcraft), air traffic control, airport management, Space
Studies, Computer Science, Atmospheric Sciences, and Earth System Science & Policy.

 Currently, the school has over 500 faculty and 1,900 students making it the second largest of UND’s degree-granting colleges.

 The present dean of the school is Dr. Paul Lindseth.
</item 13>

<item 14>
St. John's College, Belize
St. John's College has three divisions, and a number of central academic centres and activities.

 Through its three divisions, it offers a wide variety of liberal arts and science courses at the secondary, British A-level, and United States junior college
levels.

 St. John's College is a Roman Catholic institution in the Jesuit tradition, one of the oldest, largest, and most diverse educational institutions in Belize,
founded by the Jesuits in 1887.
</item 14>

<item 15>
Dalhousie University
Dalhousie University (commonly known as Dal) is a public research university in Nova Scotia, Canada, with three campuses in Halifax, a fourth in Bible Hill, and
medical teaching facilities in Saint John, New Brunswick.

 Dalhousie offers more than 4,000 courses and 180 degree programs in twelve undergraduate, graduate, and professional faculties.

 The university is a member of the U15, a group of research-intensive universities in Canada.
</item 15>

<item 16>
The text profiles diverse educational and related institutions worldwide. Highlights include Berat University (Albania), founded in 2009 and expanding to four
faculties; Rotman (Toronto), established in 1950; Auburn, Arizona, Debrecen, Copenhagen, Dalhousie and other research universities; specialist schools such as
Falmouth and Aalborghus; and private or state colleges across Ghana, Malaysia, Norway, Pakistan and elsewhere. It also covers Syracuse sororities, a
</item 16>

<item 17>
Falmouth University
Falmouth University (Cornish: Pennskol Aberfala ) is a specialist University for the creative industries based in Falmouth and Penryn, Cornwall, England.

 Founded in 1902, it had previously been the Falmouth School of Art, Falmouth College of Art and Design and then Falmouth College of Arts until it received
taught degree-awarding powers, and the right to use the title "University College", in March 2005.

 In April 2008, University College Falmouth merged with Dartington College of Arts, adding a range of Performance courses to its portfolio.

 On 27 November 2012, a communication was released to the staff and students and local press that 'University College Falmouth is to be granted full university
status in a move that will further its ambition to become one of the top five arts universities in the world.'

 On 9 December 2012, the University College was officially granted full university status by the Privy Council.

 Falmouth University was judged by The Sunday Times to be the UK’s top arts university from 2015-2017.
</item 17>

<item 18>
Rutgers University–Camden
Rutgers University–Camden is one of three regional campuses of Rutgers University, New Jersey's public research university.

 It is located in Camden, New Jersey, United States.

 Founded in the 1920s, Rutgers–Camden began as an amalgam of the South Jersey Law School and the College of South Jersey.

 It is the southernmost of the three regional campuses of Rutgers—the others being located in New Brunswick and Newark.

 The city of Camden is located on the Delaware River, east of Philadelphia.
</item 18>

<item 19>
The entries cover diverse schools, hospitals, and community institutions. They include Jesuit and other schools in the U.S., Sweden, India, Nepal, Belize, and
Japan-related programs in the U.S.; several Indian schools are fully residential, while Japanese supplementary schools serve expatriate children. U.S. district
profiles describe grade structures and administrators. Health organizations include historic and regional hospitals, Adventist HealthCare, and Common Hope’s
support for Guatemalan children. Other sites include St. John Cemetery
</item 19>

<item 20>
Delaware–William &amp; Mary football rivalry
The Delaware–William & Mary football rivalry between the Delaware Fightin' Blue Hens and the William & Mary Tribe is a match-up between two public universities,
the University of Delaware and the College of William and Mary, that are also members of the Colonial Athletic Association.

 Both schools have academic reputations that have labeled them as Public Ivies.

 Both schools are also Colonial Colleges having been founded before the United States became independent in 1776; the College of William and Mary was founded in
1693 and the University of Delaware's predecessor school was founded in 1743.
</item 20>
=== END ITEM id=aabd914740f3b2c4 ===

=== ITEM id=a0ecffee30519b1d ===
Gold sentences and facts:
Sentence 0: The time that has elapsed since the Camp David Accords has left no doubt as to their enormous ramifications on Middle Eastern politics . Most notably , the perception of Egypt within the Arab world changed . With the most powerful of the Arab militaries and a history of leadership in the Arab world under Nasser , Egypt had more leverage than any of the other Arab states to advance Arab interests . Egypt was subsequently suspended from the Arab League from 1979 until 1989 .
  Fact 0.0: Time has elapsed since the Camp David Accords.
  Fact 0.1: The passage of time has left no doubt about the enormous ramifications of the Camp David Accords on Middle Eastern politics.
  Fact 0.2: The perception of Egypt within the Arab world changed.
  Fact 0.3: The change in perception of Egypt was the most notable effect.
  Fact 0.4: Egypt had the most powerful of the Arab militaries.
  Fact 0.5: Egypt had a history of leadership in the Arab world under Nasser.
  Fact 0.6: Egypt had more leverage than any other Arab state to advance Arab interests.
  Fact 0.7: Egypt was subsequently suspended from the Arab League.
  Fact 0.8: Egypt's suspension from the Arab League lasted from 1979 until 1989.

Retrieved items:
<item 1>
Camp David Accords
New York : Continuum , 2002 . Adam Curtis ' 2004 documentary The Power of Nightmares , in its second and third part , studies the Camp David Accords from the
point of view of fundamentalist Muslims . External links Wikimedia Commons has media related to Camp David Accords . Wikisource has original text related to
this article : Camp David Accords Text of the Accords , Israeli government Text of Accords and additional material , Carter Library Israel 's Self - Rule Plan .
Knesset website , 28 December 1977 Interview with King Hussein from the Dean Peter Krogh Foreign Affairs Digital Archives 2006 Egyptian public poll on attitudes
to Israel and other countries , ' The Sun ( New York ) article . Alternate link to poll results from a BBC News article The Menachem Begin Heritage Foundation
Jaffe Center Poll on Israeli public Attitudes to the Peace Process NY Times : Anti-Semitic ' Elders of Zion ' Gets New Life on Egypt TV `` Camp David 25th
Anniversary Forum '' ( led by President Carter ) Diplomacy and peace proposals in the Arab -- Israeli conflict To 1948 1914 Damascus Protocol 1915 McMahon --
Hussein Correspondence 1916 Sykes --
</item 1>

<item 2>
Camp David Accords
On 12 December , in Resolution 34 / 65 B , she rejected more specific parts of the Camp David Accords and similar agreements , which were not in accordance with
mentioned requirements . All such partial agreements and separate treaties were strongly condemned . The part of the Camp David accords regarding the
Palestinian future and all similar ones were declared invalid . Framework peace treaty Egypt and Israel The second framework outlined a basis for the peace
treaty six months later , in particular deciding the future of the Sinai peninsula . Israel agreed to withdraw its armed forces from the Sinai , evacuate its
4,500 civilian inhabitants , and restore it to Egypt in return for normal diplomatic relations with Egypt , guarantees of freedom of passage through the Suez
Canal and other nearby waterways ( such as the Straits of Tiran ) , and a restriction on the forces Egypt could place on the Sinai peninsula , especially within
20 -- 40 km from Israel . This process would take three years to complete . Israel also agreed to limit its forces a smaller distance ( 3 km ) from the Egyptian
border , and to guarantee free passage between Egypt and Jordan .
</item 2>

<item 3>
Camp David Accords
Lastly , the biggest consequence of all may be in the psychology of the participants of the Arab - Israeli conflict . The success of Begin , Sadat , and Carter
at Camp David demonstrated to other Arab states and entities that negotiations with Israel were possible -- that progress results only from sustained efforts at
communication and cooperation . Despite the disappointing conclusion of the 1993 Oslo Accords between the PLO and Israel , and even though the 1994 Israel --
Jordan peace treaty has not fully normalized relations with Israel , both of these significant developments had little chance of occurring without the precedent
set by Camp David . Public support Although most Israelis supported the Accords , the Israeli settler movement opposed them because Sadat would not agree to a
treaty in which Israel had any presence in the Sinai Peninsula at all , Israel had to withdraw from the entire Sinai Peninsula . Israeli settlers tried to
prevent the government from dismantling their settlements . In Israel , there is lasting support of the Camp David Peace Accords , which have become a national
consensus , supported by 85 % of Israelis according to a 2001 poll taken by the Jaffee Center for Strategic Studies ( Israel based ) .
</item 3>

<item 4>
Camp David Accords
Begin insisted on the adjective `` full '' to confirm that it was the maximum political right attainable . This full autonomy was to be discussed with the
participation of Israel , Egypt , Jordan and the Palestinians . The withdrawal of Israeli troops from the West Bank and Gaza was agreed to occur after an
election of a self - governing authority to replace Israel 's military government . The Accords did not mention the Golan Heights , Syria , or Lebanon . This
was not the comprehensive peace that Kissinger , Ford , Carter , or Sadat had in mind during the previous American presidential transition . It was less clear
than the agreements concerning the Sinai , and was later interpreted differently by Israel , Egypt , and the United States . The fate of Jerusalem was
deliberately excluded from this agreement . The second part of the framework dealt with Egyptian -- Israeli relations , the real content worked out in the
second Egypt -- Israel framework . The third part , `` Associated Principles , '' declared principles that should apply to relations between Israel and all of
its Arab neighbors . Key points of the West Bank and Gaza section Egypt , Israel , Jordan and the representatives of the Palestinian people should participate
in negotiations on the resolution of the Palestinian problem in all its aspects .
</item 4>

<item 5>
Camp David Accords
Meir Rosenne and Aharon Barak . Furthermore , the absence of the media contributed to the Accord 's successes : there were no possibilities provided to either
leader to reassure his political body or be driven to conclusions by members of his opposition . An eventual scrap of negotiations by either leader would have
proven disastrous , resulting in taking the blame for the summit 's failure as well as a disassociation from the White House . Ultimately , neither Begin nor
Sadat was willing to risk those eventualities . Both of them had invested enormous amounts of political capital and time to reach an agreement . Partial
agreements Egyptian President Anwar Sadat and Israeli Prime Minister Menachem Begin acknowledge applause during a joint session of Congress in Washington , D.C.
, during which President Jimmy Carter announced the results of the Camp David Accords , 18 September 1978 . `` Remarks on the Signing of the Camp David Accords
'' Play media Jimmy Carter , seated with Egyptian President Anwar Sadat and Israeli Prime Minister Menachem Begin , makes statements at a Joint session of the
United States Congress following the Camp David Accords . Problems playing this file ? See media help .
</item 5>

<item 6>
Camp David Accords
^ Jump up to : Stein , 1999 , p. 254 . Jump up ^ Gold , 175 Jump up ^ UNGA , 7 December 1978 , Resolution 33 / 28 A. Question of Palestine ( doc.nr . A / RES /
33 / 28 ) Jump up ^ UNGA , 6 December 1979 , Resolution 34 / 70 . The situation in the Middle East ( doc.nr . A / RES / 34 / 70 ) Jump up ^ UNGA , 12 December
1979 , Resolution 34 / 65 B. Question of Palestine Archived 29 March 2012 at the Wayback Machine ... ( doc.nr . A / RES / 34 / 65 ( A-D ) ) Jump up ^ Jimmy
Carter Library , Framework for the Conclusion of a Peace Treaty between Egypt and Israel Archived 16 February 2013 at the Wayback Machine . Jump up ^ `` Egypt
'' Archived 26 January 2011 at the Wayback Machine . U.S. Department of State . March 2008 . 28 April 2008 .
</item 6>

<item 7>
Camp David Accords
According to The Continuum Political Encyclopedia of the Middle East : The normalization of relations ( between Israel and Egypt ) went into effect in January
1980 . Ambassadors were exchanged in February . The boycott laws were repealed by Egypt 's National Assembly the same month , and some trade began to develop ,
albeit less than Israel had hoped for . In March 1980 regular airline flights were inaugurated . Egypt also began supplying Israel with crude oil `` . According
to Kenneth Stein in Heroic Diplomacy : Sadat , Kissinger , Carter , Begin , and the Quest for Arab -- Israeli Peace : The Accords were another interim agreement
or step , but negotiations that flowed from the Accords slowed for several reasons . These included an inability to bring the Jordanians into the discussions ;
the controversy over settlements ; the inconclusive nature of the subsequent autonomy talks ; domestic opposition sustained by both Begin and Sadat and , in
Sadat 's case , ostracism and anger from the Arab world ; the emergence of a what became a cold peace between Egypt and Israel ; and changes in foreign policy
priorities including discontinuity in personnel committed to sustaining the negotiating process ( . )
</item 7>

<item 8>
Camp David Accords
With the withdrawal , Israel also returned Egypt 's Abu - Rudeis oil fields in western Sinai , which contained long term , commercially productive wells . The
agreement also resulted in the United States committing to several billion dollars worth of annual subsidies to the governments of both Israel and Egypt ,
subsidies which continue to this day , and are given as a mixture of grants and aid packages committed to purchasing U.S. materiel . From 1979 ( the year of the
peace agreement ) to 1997 , Egypt received military aid of US $1.3 billion annually , which also helped modernize the Egyptian military . ( This is beyond
economic , humanitarian , and other aid , which has totaled more than US $25 billion . ) Eastern - supplied until 1979 , Egypt now received American weaponry
such as the M1A1 Abrams Tank , AH - 64 Apache gunship and the F - 16 fighter jet . In comparison , Israel has received $3 billion annually since 1985 in grants
and military aid packages . Consequences The time that has elapsed since the Camp David Accords has left no doubt as to their enormous ramifications on Middle
Eastern politics .
</item 8>

<item 9>
Camp David Accords
Hussein consequently felt diplomatically snubbed . One of Carter 's regrets was allowing Sadat to claim that he could speak for Hussein if Jordan refused to
join the talks , but by then the damage was done to the Jordanians . United States President Jimmy Carter greeting Egyptian President Anwar Sadat at the White
House shortly after the Camp David Accords went into effect , 8 April 1980 . The Camp David Accords also prompted the disintegration of a united Arab front in
opposition to Israel . Egypt 's realignment created a power vacuum that Saddam Hussein of Iraq , at one time only a secondary power , hoped to fill . Because of
the vague language concerning the implementation of Resolution 242 , the Palestinian problem became the primary issue in the Arab -- Israeli conflict
immediately following the Camp David Accords ( and , arguably , until today ) . Many of the Arab nations blamed Egypt for not putting enough pressure on Israel
to deal with the Palestinian problem in a way that would be satisfactory to them . Syria also informed Egypt that it would not reconcile with the nation unless
it abandoned the peace agreement with Israel .
</item 9>

<item 10>
Camp David Accords
Begin initiative The key to an arrangement between Begin and Sadat took place on Sunday , 6 August 1978 , as a result of a telephone call made that morning to
the Israeli Prime Minister 's office by a United States citizen who had an `` idea for peace . '' The Prime Minister had not yet arrived at his office and the
caller spoke to Mr. Yechiel Kadishai , a Begin staff head . Kadishai said that `` no one was speaking with anyone and we expect a war in October . '' He also
told the caller that if any high level talks were to occur the caller could be assured that they would be using his approach . Begin arrived , was informed of
the plan , and contacted Sadat who agreed to the plan on that day . On the next day , Secretary of State Cyrus Vance traveled to the Middle East to obtain
firsthand confirmation of the agreement between Israel and Egypt . The following day , Tuesday , 8 August , the Camp David meeting was scheduled to take place
in exactly 4 weeks time ; on 5 September 1978 . The plan was that Israel agreed on 6 August to return the land to Egypt .
</item 10>

<item 11>
Camp David Accords
Arab -- Israeli peace diplomacy and treaties Treaties and meetings Paris Peace Conference , 1919 Faisal -- Weizmann Agreement ( 1919 ) 1949 Armistice Agreements
Geneva Conference ( 1973 ) Camp David Accords ( 1978 ) Egypt -- Israel Peace Treaty ( 1979 ) Madrid Conference of 1991 Oslo Accords ( 1993 ) Israel -- Jordan
peace treaty ( 1994 ) Camp David 2000 Summit General articles International law and the Arab -- Israeli conflict Israeli -- Palestinian peace process List of
Middle East peace proposals Projects working for peace among Israelis and Arabs See also 1948 Arab -- Israeli War 1956 Suez War 1967 Six - Day War 1970 War of
Attrition 1973 Yom Kippur War Arab -- Israeli conflict Arab League and the Arab -- Israeli conflict Egypt -- Israel relations Israeli -- Palestinian conflict
Proposals for a Palestinian state References Jump up ^ Camp David Accords -- Israeli Ministry of Foreign Affairs Archived 3 September 2011 at the Wayback
Machine . Jump up ^ http://www.cartercenter.org/news/documents/doc1482.html ^ Jump up to : Stein , Kenneth .
</item 11>

<item 12>
Camp David Accords
1 Key points of the West Bank and Gaza section 3.1. 2 UN Rejection of the Middle East Framework 3.2 Framework Peace Treaty Egypt and Israel 4 Consequences 5
Public support 6 Criticism of the Accords 7 Assassination of Anwar Sadat 8 Arab -- Israeli peace diplomacy and treaties 9 See also 10 References 11 Further
reading 12 External links Preceding diplomacy Carter initiative Carter 's and Secretary of State Cyrus Vance 's exploratory meetings gave a basic plan for
reinvigorating the peace process based on a Geneva Peace Conference and had presented three main objectives for Arab -- Israeli peace : Arab recognition of
Israel 's right to exist in peace , Israel 's withdrawal from occupied territories gained in the Six - Day War through negotiating efforts with neighboring Arab
nations to ensure that Israel 's security would not be threatened and securing an undivided Jerusalem . The Camp David Accords were the result of 14 months of
diplomatic efforts by Egypt , Israel , and the United States that began after Jimmy Carter became President .
</item 12>

<item 13>
Camp David Accords
Camp David Accords - wikipedia Camp David Accords Jump to : navigation , search Camp David Accords Framework for Peace in the Middle East and Framework for the
Conclusion of a Peace Treaty between Egypt and Israel Celebrating the signing of the Camp David Accords : Menachem Begin , Jimmy Carter , Anwar Sadat Type
Bilateral treaty Signed 17 September 1978 ( 1978 - 09 - 17 ) Location Washington , DC , United States Original signatories Egypt Israel Signatories Menachem
Begin ( Prime Minister of Israel ) Anwar Sadat ( President of Egypt ) Jimmy Carter ( President of the United States ) Ratifiers Egypt Israel Language English
French The Camp David Accords were signed by Egyptian President Anwar Sadat and Israeli Prime Minister Menachem Begin on 17 September 1978 , following twelve
days of secret negotiations at Camp David . The two framework agreements were signed at the White House , and were witnessed by United States President Jimmy
Carter . The second of these frameworks ( A Framework for the Conclusion of a Peace Treaty between Egypt and Israel ) led directly to the 1979 Egypt -- Israel
Peace Treaty .
</item 13>

<item 14>
Camp David Accords
The issues of Israeli settlement withdrawal from the Sinai and the status of the West Bank created what seemed to be an impasse . In response , Carter had the
choice of trying to salvage the agreement by conceding the issue of the West Bank to Begin , while advocating Sadat 's less controversial position on the
removal of all settlements from the Sinai Peninsula . Or he could have refused to continue the talks , reported the reasons for their failure , and allowed
Begin to bear the brunt of the blame . Carter chose to continue and for three more days negotiated . During this time , Carter even took the two leaders to the
nearby Gettysburg National Military Park in the hopes of using the American Civil War as a simile to their own struggle . Consequently , the 13 days marking the
Camp David Accords were considered a success . Partly due to Carter 's determination in obtaining an Israeli - Egyptian agreement , a full two - week pledge to
a singular international problem . Additionally , Carter was beneficiary to a fully pledged American foreign team . Likewise , the Israeli delegation had a
stable of excellent talent in Ministers Dayan and Weizman and legal experts Dr.
</item 14>

<item 15>
Camp David Accords
88 . ( Carter ) outlined to Begin his program , which consisted of five points : ( 1 ) achieve a comprehensive peace affecting all of Israel 's neighbors : ( 2
) peace to be based on UN Resolution 242 : ( 3 ) peace would involve open borders and free trade ; ( 4 ) peace would call for Israeli withdrawal from occupied
territories to secure borders ; ( 5 ) a Palestinian entity ( but not an independent nation ) should be created . Begin responded that he could accept all of
these points except the Palestinian entity . Jump up ^ http://countrystudies.us/jordan/19.htm ^ Jump up to : The Middle East : ten years after Camp David ,
William B. Quandt , pg. 9 Jump up ^ Stein 1999 , p. 7 . Jump up ^ Feron , James . `` Menachem Begin , Guerrilla Leader Who Became Peacemaker . '' The New York
Times . 9 March 1992 . 15 February 2009 .
</item 15>

<item 16>
Camp David Accords
Most notably , the perception of Egypt within the Arab world changed . With the most powerful of the Arab militaries and a history of leadership in the Arab
world under Nasser , Egypt had more leverage than any of the other Arab states to advance Arab interests . Egypt was subsequently suspended from the Arab League
from 1979 until 1989 . When the Camp David accords were signed , Jordan 's King Hussein saw it as a slap to the face when Sadat volunteered Jordan 's
participation in deciding how functional autonomy would work . More specifically , Sadat effectively said that Jordan would have a role in how the West Bank
would be administered . Like the Rabat Summit Resolution , the Camp David Accords circumscribed Jordan 's objective to reassert its control over the West Bank .
Focusing as it did on Egypt , the Carter administration accepted Sadat 's claim that he could deliver Hussein . However , with Arab world opposition building
against Sadat , Jordan could not risk accepting the Accords without the support from powerful Arab neighbours , like Iraq , Saudi Arabia , and Syria . Hussein
consequently felt diplomatically snubbed .
</item 16>

<item 17>
Camp David Accords
Problems playing this file ? See media help . The Camp David Accords comprise two separate agreements : `` A Framework for Peace in the Middle East '' and `` A
Framework for the Conclusion of a Peace Treaty between Egypt and Israel '' , the second leading towards the Israel - Egypt Peace Treaty signed in March 1979 .
The agreements and the peace treaty were both accompanied by `` side - letters '' of understanding between Egypt and the U.S. and Israel and the U.S. Framework
for peace in the Middle East The preamble of the `` Framework for Peace in the Middle East '' starts with the basis of a peaceful settlement of the Arab --
Israeli conflict : The agreed basis for a peaceful settlement of the conflict between Israel and its neighbors is United Nations Security Council Resolution 242
, in all its parts . The framework itself consists of 3 parts . The first part of the framework was to establish an autonomous self - governing authority in the
West Bank and the Gaza strip and to fully implement Resolution 242 . The Accords recognized the `` legitimate rights of the Palestinian people '' , a process
was to be implemented guaranteeing the full autonomy of the people within a period of five years .
</item 17>

<item 18>
Camp David Accords
Accompanied by their capable negotiating teams and with their respective interests in mind , both leaders converged on Camp David for 13 days of tense and
dramatic negotiations from 5 to 17 September 1978 . By all accounts , Carter 's relentless drive to achieve peace and his reluctance to allow the two men to
leave without reaching an agreement are what played the decisive role in the success of the talks . Carter 's advisers insisted on the establishment of an
Egyptian - Israeli agreement which would lead to an eventual solution to the Palestine issue . They believed in a short , loose , and overt linkage between the
two countries amplified by the establishment of a coherent basis for a settlement . However , Carter felt they were not `` aiming high enough '' and was
interested in the establishment of a written `` land for peace '' agreement with Israel returning the Sinai Peninsula and West Bank . Numerous times both the
Egyptian and Israeli leaders wanted to scrap negotiations , only to be lured back into the process by personal appeals from Carter .
</item 18>

<item 19>
Camp David Accords
The plan was that Israel agreed on 6 August to return the land to Egypt . Sadat 's then waning popularity would be greatly enhanced as a result of such an
achievement . Israel 's security was insured by the specific activities to take place during the `` transition period . '' Those activities also were included
in the `` idea for peace '' communicated to Begin 's office on 6 August . Sadat initiative Menachem Begin , Jimmy Carter and Anwar Sadat at Camp David , 1978
President Anwar El Sadat came to feel that the Geneva track peace process was more show than substance , and was not progressing , partly due to disagreements
with his Arab ( mainly Syria , Libya , and Iraq ) and his communist allies . He also lacked confidence in the Western powers to pressure Israel after a meeting
with the Western leaders . His frustration boiled over , and after clandestine preparatory meetings between Egyptian and Israeli officials , unknown even to the
NATO countries , in November 1977 , Sadat became the first Arab leader to visit Israel . On 9 November 1977 , President Sadat startled the world by announcing
to parliament his intention to go to Jerusalem and speak before the Knesset .
</item 19>

<item 20>
Camp David Accords
The efforts initially focused on a comprehensive resolution of disputes between Israel and the Arab countries , gradually evolving into a search for a bilateral
agreement between Israel and Egypt . Upon assuming office on January 20 , 1977 , President Carter moved to rejuvenate the Middle East peace process that had
stalled throughout the 1976 presidential campaign in the United States . Following the advice of a Brookings Institution report , Carter opted to replace the
incremental , bilateral peace talks which had characterized Henry Kissinger 's shuttle diplomacy following the 1973 Yom Kippur War with a comprehensive ,
multilateral approach . The Yom Kippur War further complicated efforts to achieve the objectives written in United Nations Security Council Resolution 242 .
Israel 's Prime Minister Yitzhak Rabin and his successor , Menachem Begin , were both skeptical of an international conference . While Begin , who took office
in May 1977 , officially favored the reconvening of the conference , perhaps even more vocally than Rabin , and even accepted the Palestinian presence , in
actuality the Israelis and the Egyptians were secretly formulating a framework for bilateral talks .
</item 20>
=== END ITEM id=a0ecffee30519b1d ===

=== ITEM id=09c806e2993c62f9 ===
Gold sentences and facts:
Sentence 0: Ferdi Taygan (born December 5, 1956), is a former professional tennis player from the United States.
  Fact 0.0: Ferdi Taygan was born on December 5, 1956
  Fact 0.1: Ferdi Taygan is a former professional tennis player
  Fact 0.2: Ferdi Taygan is from the United States
Sentence 1: Mahesh Shrinivas Bhupathi (born 7 June 1974) is a retired Indian professional tennis player.
  Fact 1.0: Mahesh Shrinivas Bhupathi was born on 7 June 1974
  Fact 1.1: Mahesh Shrinivas Bhupathi is a retired Indian professional tennis player

Retrieved items:
<item 1>
Jürgen Melzer
Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.

 He reached a career-high singles ranking of world No. 8 in April 2011, and a doubles ranking of world No. 6 in September 2010.

 He is a left-handed tennis player, but is right-handed in everyday life.

 He has a younger brother, Gerald Melzer, with whom he has played doubles in several tournaments.
</item 1>

<item 2>
1982 French Open – Men's Doubles
The Men's Doubles tournament at the 1982 French Open was held from 24 May until 6 June 1982 on the outdoor clay courts at the Stade Roland Garros in Paris,
France.

 Sherwood Stewart and Ferdi Taygan won the title, defeating Hans Gildemeister and Belus Prajoux in the final.
</item 2>

<item 3>
2010 Australian Open – Mixed Doubles
Sania Mirza and Mahesh Bhupathi were the defending champions.

 They accepted the invitation for the tournament, but withdrew before their match against Carly Gullickson and Bernard Tomic and were replaced by Akgul
Amanmuradova and Rik de Voest.
</item 3>

<item 4>
Adel Ferdosipour
Adel Ferdosipour (Persian:عادل فردوسی پور ; born 2 October 1974), is an Iranian journalist, translator,university teacher, football commentator and television
show host and producer.

 He is the host and producer of the popular TV show "Navad" ("ninety" in Persian language, referencing the standard duration of an association football match).

 The TV show "Navad" has been on air for 19 years now.

 His parents are from Rafsanjan, a city in Kerman Province.

 He is an alumnus of Sharif University of Technology and PHD student of media management at University of Tehran and also a lecturer of professional language.

 Adel is a close friend of Ali Daei as they both attended the same university.

 He is a member and the captain of celebrities team in Iran.
</item 4>

<item 5>
Mahesh Bhupathi Tennis Academy
Mahesh Bhupathi Tennis Academy is a tennis training facility started by Indian tennis player Mahesh Bhupathi.

 The Academy has facilities across 9 states in India as well as in the UAE.
</item 5>

<item 6>
1982 U.S. Pro Indoor – Doubles
Marty Riessen and Sherwood Stewart were the defending champions, but Riessen did not participate this year.

 Stewart partnered Ferdi Taygan, finishing runner-up.
</item 6>

<item 7>
2004 Canada Masters – Doubles
The 2004 Canada Masters – Doubles was the men's singles event of the one hundred and fifteenth edition of the Canada Masters; a WTA Tier I tournament and the
most prestigious men's tennis tournament held in Canada.

 Mahesh Bhupathi and Max Mirnyi were the defending champions.

 They were both present but did not compete together.

 Mirnyi partnered with Jonas Björkman, but Bhupathi and partner Leander Paes defeated them 6–4, 6–2, in the final.
</item 7>

<item 8>
Mahesh Bhupathi
Mahesh Shrinivas Bhupathi (born 7 June 1974) is a retired Indian professional tennis player.

 In 1997, he became the first Indian to win a Grand Slam tournament (with Rika Hiraki).

 With his win at the Australian Open mixed doubles in 2006, he joined the elite group of eight tennis players who have achieved a career Grand Slam in mixed
doubles.

 He is also the founder of International Premier Tennis League.

 In December 2016, Bhupathi was appointed as India's next non-playing Davis Cup captain and took over the reins from Anand Amritraj in February 2017.
</item 8>

<item 9>
Gerald Melzer
Gerald Melzer (born 13 July 1990) is a professional Austrian tennis player.

 As a qualifier, he reached the semifinals of Münich in 2015.

 He achieved a career-high singles ranking of world No. 68 in November 2016.
</item 9>

<item 10>
1983 Donnay Indoor Championships – Doubles
Pavel Složil and Sherwood Stewart were the defending champions, but Složil did not participate this year.

 Stewart partnered Ferdi Taygan, losing in the first round.
</item 10>

<item 11>
1983 Volvo International – Doubles
Sherwood Stewart and Ferdi Taygan were the defending champions but they competed with different partners that year, Stewart with Mark Edmondson and Taygan with
Cássio Motta.
</item 11>

<item 12>
1982 US Open – Mixed Doubles
Anne Smith and Kevin Curren were the defending champions and won in the final 6–7, 7–6 (7–4), 7–6 (7–5) against Barbara Potter and Ferdi Taygan.
</item 12>

<item 13>
Ferdi Taygan
Ferdi Taygan (born December 5, 1956), is a former professional tennis player from the United States.

 He is of Turkish descent.
</item 13>

<item 14>
1982 Volvo Masters – Doubles
Peter Fleming and John McEnroe won in the final 6–4, 6–3 against Sherwood Stewart and Ferdi Taygan.
</item 14>

<item 15>
Hicham Arazi
During his career, he notably gained victories over former World No. 1s and Grand Slam champions Roger Federer, Andre Agassi, Yevgeny Kafelnikov, Marat Safin,
Lleyton Hewitt, Juan Carlos Ferrero, Carlos Moyá and Jim Courier.
</item 15>

<item 16>
Mehmed VI
Mehmed VI (Ottoman Turkish: محمد السادس‎ "Meḥmed-i sâdis", وحيد الدين "Vahideddin", Turkish: "Vahideddin" or "VI.

 Mehmed" ), who is also known as "Şahbaba" (meaning "Emperor-father") among his relatives, (14 January 1861 – 16 May 1926) was the 36th and last Sultan of the
Ottoman Empire, reigning from 1918 to 1922.

 The brother of Mehmed V, he acceded to the throne as the eldest male member of the House of Osman after the 1916 suicide of Abdülaziz's son Şehzade Yusuf
Izzeddin, the heir to the throne.

 He was girded with the Sword of Osman on 4 July 1918, as the thirty-sixth "padishah".
</item 16>

<item 17>
Marat Safin
Marat Mubinovich Safin (Russian: Мара́т Муби́нович Са́фин ; ] , Tatar: Марат Мөбин улы Сафин "Marat Möbin uğlı Safin" ; born 27 January 1980) is a Russian
politician and retired professional tennis player.

 He achieved the Association of Tennis Professionals (ATP) world No. 1 singles ranking on November 20, 2000.

 Nobody taller than Safin has ever reached his world number-one ranking.

 Safin is the older brother of former world No. 1 WTA player, Dinara Safina.

 They are the first and only brother–sister tandem in tennis history who have both achieved No. 1 rankings.

 On court, Safin was famous for his emotional outbursts and sometimes fiery temper.
</item 17>

<item 18>
Carlos Fernandes (tennis)
Carlos Fernandes (1936-) is a retired Brazilian tennis player.

 He had a good all-round game with excellent passing shots and moved fast around the court.

 Fernandes had a reputation for being a charismatic ladies man.

 He later became a coach.

 He made his Grand Slam debut at Wimbledon 1957, losing in the opening round to Jorgen Ulrich.

 At Roland Garros in 1958, Fernandes lost in round one to Pierre Darmon.

 At Wimbledon he lost in round one to Butch Buchholz.

 At 1959 French Open, Fernandes lost in round three to Jacques Brichant.At Wimbledon he lost in round two to Neale Fraser.

 At French Open 1960, Fernandes lost in round three to Bobby Wilson and at Wimbledon lost in round two to Wolfgang Stuck.

 At 1961 French Open, Fernandes achieved his best Grand Slam singles result by beating Pierre Darmon and Bob Hewitt before losing to Jan-Erik Lundquist in the
quarter finals.

 He lost in round two of Wimbledon to Wilson.

 At Roland Garros 1962, Fernandes lost to Lundquist in round two.
</item 18>

<item 19>
2015 Malaysian Open – Doubles
Tímea Babos and Chan Hao-ching were the defending champions, but Chan chose not to participate this year.

 Babos chose to play in Monterrey, but lost in the first round.
</item 19>

<item 20>
Carlos Fernandes (tennis)
At Roland Garros 1962, Fernandes lost to Lundquist in round two.

 At Wimbledon he lost in round one to Neale Fraser's brother John.

 At 1963 French Open he lost in round one to Christian Duxin.

 In round one of Wimbledon he led a young Arthur Ashe by two sets to 0, but lost in five sets.

 At Wimbledon 1964 he lost in round two to Gene Scott.

 An ankle injury in 1964 took its' toll and Fernandes played less after that.

 As Open tennis arrived, Fernandes was reaching the end of his career.

 He lost in round one of 1968 French Open to Bernard Montrenaud.

 At Wimbledon he lost in round one to Mike Sangster.
</item 20>
=== END ITEM id=09c806e2993c62f9 ===

=== ITEM id=0d2fe78a6a3e11c0 ===
Gold sentences and facts:
Sentence 0: John André (2 May 1750 – 2 October 1780) was a British Army officer hanged as a spy by the Continental Army during the American Revolutionary War for assisting Benedict Arnold's attempted surrender of the fort at West Point, New York to the British.
  Fact 0.0: John André lived from 2 May 1750 to 2 October 1780.
  Fact 0.1: John André was a British Army officer.
  Fact 0.2: John André was hanged as a spy by the Continental Army during the American Revolutionary War.
  Fact 0.3: John André was hanged for assisting Benedict Arnold's attempted surrender of the fort at West Point, New York, to the British.
Sentence 1: Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American Continental Army, and later defected to the British Army.
  Fact 1.0: Benedict Arnold lived from January 14, 1741 (Old Style: January 3, 1740) to June 14, 1801.
  Fact 1.1: Benedict Arnold was a general during the American Revolutionary War.
  Fact 1.2: Benedict Arnold fought for the American Continental Army.
  Fact 1.3: Benedict Arnold later defected to the British Army.

Retrieved items:
<item 1>
John Bowman: Kentucky’s first county lieutenant, sheriff, and county-court justice; Revolutionary War officer under George Rogers Clark. Joseph Follett: Civil
War soldier awarded the Medal of Honor for actions at Island Number Ten and Stones River. Benjamin Lincoln: Continental major general involved in the Saratoga,
Charleston, and Yorktown surrenders. Benedict Arnold defected to Britain after plotting to surrender West Point; John André was hanged for aiding him. Andrew
Bryan founded Savannah’s first Black Baptist churches.
</item 1>

<item 2>
List of Continental Army units
The Continental Army was the national army of first the Thirteen Colonies, and then the independent United States, during the American Revolutionary War,
established by a resolution of the Congress on June 14, 1775, three days before the Battle of Bunker Hill, where it saw its first action under that title.

.

 The Continental Congress took a number of steps in the spring of 1775 to create the army in response to the Battles of Lexington and Concord in April and the
seizure of Fort Ticonderoga in May.

 The units composing the Continental Army changed frequently, especially in the first two years of the war.

 From 1777 to the close of the war, the organization of the Continental Army became progressively more systematic and sophisticated.

 The Continental Army that served at Yorktown in 1781 bore very little resemblance to the Continental Army that blockaded Boston in 1775.
</item 2>

<item 3>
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
</item 3>

<item 4>
John F. Anderson
John Francis Anderson was an officer in the Union Army during the American Civil War.

 When the war broke out, Anderson who was the son of Maine's former Governor Hugh J. Anderson was initially commissioned First Lieutenant in the militia; and on
September 2, 1861, Anderson became the adjutant of the 24th Regiment Massachusetts Volunteer Infantry.

 He was appointed to Maj. Gen. John G. Foster's staff as a major and an aide-de-camp on June 9, 1863 and served with that officer for most of the remainder of
the war, resigning on March 27, 1865.

 On December 11, 1866, President Andrew Johnson nominated Major Anderson to the honorary grade of brevet brigadier general, to rank from March 13, 1865 and the
United States Senate confirmed the award on February 6, 1867.
</item 4>

<item 5>
Siege of Yorktown
The Siege of Yorktown, also known as the Battle of Yorktown, the Surrender at Yorktown, German Battle or the Siege of Little York, ending on October 19, 1781,
at Yorktown, Virginia, was a decisive victory by a combined force of American Continental Army troops led by General George Washington and French Army troops
led by the Comte de Rochambeau over a British Army commanded by British peer and Lieutenant General Charles Cornwallis.

 The culmination of the Yorktown campaign, the siege proved to be the last major land battle of the American Revolutionary War in the North American theater, as
the surrender by Cornwallis, and the capture of both him and his army, prompted the British government to negotiate an end to the conflict.

 The battle boosted faltering American morale and revived French enthusiasm for the war, as well as undermining popular support for the conflict in Great
Britain.
</item 5>

<item 6>
Benjamin Lincoln
Benjamin Lincoln (January 24, 1733 (O.S. January 13, 1732) – May 9, 1810) was an American army officer.

 He served as a major general in the Continental Army during the American Revolutionary War.

 Lincoln is notable for being involved in three major surrenders during the war: his participation in the Battles of Saratoga (sustaining a wound shortly
afterward) contributed to John Burgoyne's surrender of a British army, he oversaw the largest American surrender of the war at the 1780 Siege of Charleston,
and, as George Washington's second in command, he formally accepted the British surrender at Yorktown.
</item 6>

<item 7>
Benedict Arnold
Benedict Arnold (January 14, 1741 [O.S. January 3, 1740] June 14, 1801) was a general during the American Revolutionary War, who fought for the American
Continental Army, and later defected to the British Army.

 While a general on the American side, he obtained command of the fortifications at West Point, New York (which after 1802 would become the site of the U.S.
Military Academy), overlooking the cliffs at the Hudson River (upriver from British-occupied New York City), and planned to surrender them to British forces.

 This plan was exposed in September 1780.

 He was commissioned into the British Army as a brigadier general.
</item 7>

<item 8>
John Logan (pioneer)
John Logan (1747July 1807) was a pioneer and politician from the U.S. state of Virginia and later, Kentucky.

 He participated in Lord Dunmore's War in 1774, serving under his brother, Benjamin.

 After moving to Kentucky County, Virginia, he took part in several expeditions against the Shawnee, including some led by Daniel Boone, John Bowman, and George
Rogers Clark.

 After Kentucky County was split into three counties, Logan represented his home county, Lincoln in the Virginia House of Delegates and at several of the
conventions that effected the separation of Virginia from Kentucky.
</item 8>

<item 9>
Joseph R. Anderson
Joseph Reid Anderson (February 16, 1813 – September 7, 1892) was an American civil engineer, industrialist, and soldier.

 During the American Civil War he served as a Confederate general, and his Tredegar Iron Company was a major source of munitions and ordnance for the
Confederate States Army.

 Starting with a small forge and rolling mill in the mid-1830s, It was a flourishing operation by 1843 when he leased it.

 He eventually bought the company outright in 1848 and forcefully and aggressively built Tredegar Iron Works into the South's largest and most significant iron
works.

 When the Civil War broke out he entered the Army as a Brigadier General in 1861.

 Shortly after he was wounded and then resigned from the Army returning to the iron works.

 It was the Confederacy's major (and for much of the war only) source of cannons and munitions, employing some 900 workers, most of whom slaves.

 His plant was confiscated by the United States In 1865, but returned to him in 1867 and he remained president until his death.

 Anderson was very active in local civic and political affairs.
</item 9>

<item 10>
Lewis Nicola
Lewis Nicola (1717 – August 9, 1807) was an Irish-born American military officer, merchant, and writer who held various military and civilian positions
throughout his career.

 Nicola is most notable for authoring the Newburgh letter, which urged George Washington to assume a royal title.

 Born in Dublin, Ireland, Nicola had been an officer in the British Army, serving in Europe before immigrating to the Thirteen Colonies.

 Establishing a residence in Philadelphia with his family, Nicola opened a library in 1767 and was active in colonial philosophical organizations.

 As a result of his work to establish the American Philosophical Society, he was elected as one of its curators.

 When the American Revolution broke out, Nicola offered his services to the colonial government, which eventually appointed him to various positions with local
forces.
</item 10>

<item 11>
Westervelt massacre
Ten of the seventeen settlers killed were members of the Westervelt family.

 The victims included men, women, and children.

 The Indians responsible for the massacre were allied to the British and received ₤5 for each victim's scalp cut off and returned to the British authorities.

 The Indians were thus awarded ₤85 by the British for massacring the Dutch settlers.

 The Westervelt Massacre had a chilling effect on the region.

 A number of settlers from Low Dutch Station joined Colonel George Rogers Clark's militia after the massacre.
</item 11>

<item 12>
Battle of Blue Licks
The Battle of Blue Licks, fought on August 19, 1782, was one of the last battles of the American Revolutionary War.

 The battle occurred ten months after Lord Cornwallis's famous surrender at Yorktown, which had effectively ended the war in the east.

 On a hill next to the Licking River in what is now Robertson County, Kentucky (but was then in Kentucky County, Virginia), a force of about 50 American and
Canadian Loyalists along with 300 American Indians ambushed and routed 182 Kentucky militiamen.

 It was the last victory for the Loyalists and Natives during the frontier war.
</item 12>

<item 13>
The entries span Revolutionary War figures, battles, and units; a Scottish clan battle; a 17th-century Ukrainian-Polish battle; and a Civil War regiment.
Benjamin Logan led Kentucky militia and statehood efforts; his brother John served in Virginia politics and became Kentucky’s first treasurer. Frontier
conflicts included the 1780 Westervelt massacre, 1782 Blue Licks defeat, and Clark’s 1780 Piqua campaign. Other topics include Yorktown, Germantown, the
</item 13>

<item 14>
Battle of Piqua
The Battle of Piqua, also known as the Battle of Pekowee or Pekowi, was part of the western campaign during the American Revolutionary War.

 Led by General George Rogers Clark, over 1,000 soldiers (among them Daniel Boone and Simon Kenton) crossed the Ohio River near present-day Cincinnati and
burned five Shawnee villages, including Old Chillicothe, along the Little Miami River.

 Peter Loramie's Store, a British trading post-located in what was later Fort Loramie, Ohio in Shelby County, Ohio-, was also burned by Clark's men.

 The Shawnee gradually withdrew during the first few days before finally engaging American forces 7 miles west of Springfield, Ohio on August 8, 1780.

 Joseph Rogers, a cousin of George Rogers Clark, had previously accompanied him to Kentucky and was later captured by the Shawnee near Maysville.

 Despite having been adopted by the tribe, he was killed during the battle while trying to join American forces.
</item 14>

<item 15>
Westervelt massacre
The Westervelt massacre, also known as the Westerfield massacre, was an indigenous attack on a caravan of Dutch frontier settlers that occurred during the
American Revolutionary War around 3:00 am on June 27, 1780 in Kentucky County, Virginia, the present day state of Kentucky.

 It remains one of the largest massacres in Kentucky state history.

 The settlers were traveling southeast from Low Dutch Station to Harrod's Town.

 The settler relocation was in part a reaction to British Captain Henry Bird's invasion of Kentucky.

 The area immediately east of Low Dutch Station had been overrun with British allied Indians.

 Harrod's Town was fortified and a move south would lead the settlers away from Captain Bird's invading army from the north.

 The caravan was ambushed in a surprise attack, during the night, after a day's travel of twelve miles.

 The exact location of the massacre is not definitively known.

 However, it is likely to have occurred at Floyd's Fork and Broad Run.

 The caravan was formed by Jacobus Westervelt and consisted of forty-one settlers from ten different families.

 Ten of the seventeen settlers killed were members of the Westervelt family.
</item 15>

<item 16>
Battle of Germantown
The Battle of Germantown was a major engagement in the Philadelphia campaign of the American Revolutionary War.

 It was fought on October 4, 1777, at Germantown, Pennsylvania, between the British Army led by Sir William Howe, and the American Continental Army, with the
2nd Canadian Regiment, under George Washington.
</item 16>

<item 17>
Board of War
The Board of War, also known as the Board of War and Ordnance, was created by the Second Continental Congress as a special standing committee to oversee the
American Continental Army's administration and to make recommendations regarding the army to Congress.

 On January 24, 1776, Congressional delegate Edward Rutledge, echoing Gen. George Washington's own concerns, suggested that a war office similar to Britain's be
established.

 Pressure from Washington and the large volume of military business led Congress to establish the Board of War and Ordnance on June 12, 1776.

 Five delegates of Congress, initially John Adams, Roger Sherman, Benjamin Harrison, James Wilson, and Edward Rutledge, assisted by a permanent secretary,
Richard Peters, composed the Board of War.

 They assumed the prescribed responsibilities for compiling a master roster of all Continental Army officers; monitoring returns of all troops, arms, and
equipment; maintaining correspondence files; and securing prisoners of war.

 The Board of War began functioning on June 21, 1776.
</item 17>

<item 18>
Benjamin Logan
Benjamin Logan (c.1742 – December 11, 1802) was an American pioneer, soldier, and politician from Shelby County, Kentucky.

 As colonel of the Kentucky County, Virginia militia during the American Revolutionary War, he was second-in-command of all the militia in Kentucky.

 He was also a leader in Kentucky's efforts to become a state.

 His brother, John Logan, was the first state treasurer of Kentucky.
</item 18>

<item 19>
John André
John André (2 May 1750 – 2 October 1780) was a British Army officer hanged as a spy by the Continental Army during the American Revolutionary War for assisting
Benedict Arnold's attempted surrender of the fort at West Point, New York to the British.
</item 19>

<item 20>
William Farrar Smith
William Farrar Smith (February 17, 1824 – February 28, 1903), known as ‘Baldy’ Smith, was a Union general in the American Civil War, notable for attracting the
extremes of glory and blame.

 He was praised for his gallantry in the Seven Days Battles and the Battle of Antietam, but was demoted for insubordination after the disastrous defeat at the
Battle of Fredericksburg.

 As chief engineer of the Army of the Cumberland, he achieved recognition by restoring a supply line that saved that army from starvation and surrender, known
the “Cracker Line”, that helped Union troops to success in the Chattanooga Campaign in the autumn of 1863.

 Leading the first operation against Petersburg, Smith’s hesitation, possibly illness-related, cost the Union a prime opportunity for a quick end to the war,
and he was relieved of command.
</item 20>
=== END ITEM id=0d2fe78a6a3e11c0 ===
