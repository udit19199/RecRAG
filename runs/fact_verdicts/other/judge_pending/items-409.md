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

=== ITEM id=79ea94185a7944dd ===
Gold sentences and facts:
Sentence 0: At the Council , following advice offered by Simon Peter ( Acts 15 : 7 -- 11 and Acts 15 : 14 ) , Barnabas and Paul gave an account of their ministry among the gentiles ( Acts 15 : 12 ) , and the apostle James quoted from the words of the prophet Amos ( Acts 15 : 16 -- 17 , quoting Amos 9 : 11 -- 12 ) . James added his own words to the quotation : `` Known to God from eternity are all His works '' and then submitted a proposal , which was accepted by the Church and became known as the Apostolic Decree :
  Fact 0.0: Simon Peter offered advice at the Council, recorded in Acts 15:7-11 and Acts 15:14.
  Fact 0.1: Barnabas and Paul gave an account of their ministry among the gentiles at the Council, recorded in Acts 15:12.
  Fact 0.2: The account given by Barnabas and Paul followed advice offered by Simon Peter.
  Fact 0.3: The apostle James quoted from the words of the prophet Amos, recorded in Acts 15:16-17.
  Fact 0.4: The apostle James quoted Amos 9:11-12.
  Fact 0.5: James added his own words to the quotation: 'Known to God from eternity are all His works'.
  Fact 0.6: James submitted a proposal.
  Fact 0.7: The proposal was accepted by the Church.
  Fact 0.8: The proposal became known as the Apostolic Decree.

Retrieved items:
<item 1>
Council of Jerusalem
In the view of some scholars , the reminder of James and the elders here is an expression of concern that Paul was not fully teaching the decision of the
Jerusalem Council 's letter to Gentiles , particularly in regard to non-strangled kosher meat , which contrasts with Paul 's advice to Gentiles in Corinth , to
`` eat whatever is sold in the meat markets '' ( 1 Corinthians 10 : 25 ) . Historicity ( edit ) See also : Historical reliability of the Acts of the Apostles
The description of the Apostolic Council in Acts 15 , generally considered the same event described in Galatians 2 , is considered by some scholars to be
contradictory to the Galatians account . The historicity of Luke 's account has been challenged , and was rejected completely by some scholars in the mid to
late 20th century . However , more recent scholarship inclines towards treating the Jerusalem Council and its rulings as a historical event , though this is
sometimes expressed with caution .
</item 1>

<item 2>
Council of Jerusalem
Paul writes of laying his gospel before the others `` privately , '' not as in a Council . It has been argued that Galatians was written as Paul was on his way
to the Council ( see Paul the Apostle ) . Raymond E. Brown in Introduction to the New Testament argues that they are the same event but each from a different
viewpoint with its own bias . ^ Acts 16 says Paul personally circumcised Timothy , even though his father was Greek , because his mother was a Jewish believer ,
i.e. a Jewish Christian . ^ Some took `` freedom in Christ '' to mean lawlessness , for example , Acts 21 : 21 . ^ Possibly a reference to the Ebionites ^ Acts
15 : 19 ^ Hans Conzelmann ^ Christopher Rowland , Christian Origins ( SPCK 1985 ) p. 234 References ( edit ) Jump up ^ Whether or not Galatians 2 : 1 -- 10 is a
record of the Council of Jerusalem or a different event is not agreed . Paul writes of laying his gospel before the others `` privately '' , not in a Council .
</item 2>

<item 3>
Council of Jerusalem
, Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of Judaism : The Early Roman Period '' , volume 3 , p. 744 ( 2008 ) .
Cambridge University Press . Jump up ^ `` However , numerous scholars have challenged the historicity of the Jerusalem Council as related by Acts , Paul 's
presence there in the manner that Luke describes , the issue of idol - food being thrust on Paul 's Gentile mission , and the historical reliability of Acts in
general . '' , Fotopolous , `` Food Offered to Idols in Roman Corinth : a socio - rhetorical reconsideration '' , pp. 181 -- 182 ( 2003 ) . Mohr Siebeck . Jump
up ^ `` Sahlin rejects the historicity of Acts completely ( Der Messias und das Gottesvolk ( 1945 ) ) . Haenchen 's view is that the Apostolic Council `` is an
imaginary construction answering to no historical reality '' ( The Acts of the Apostles ( Engtr 1971 ) , p. 463 ) .
</item 3>

<item 4>
Council of Jerusalem
The council decided that Gentile converts to Christianity were not obligated to keep most of the Law of Moses , including the rules concerning circumcision of
males . The Council did , however , retain the prohibitions on eating blood , meat containing blood , and meat of animals not properly slain , and on
fornication and idolatry , sometimes referred to as the Apostolic Decree or Jerusalem Quadrilateral . Accounts of the council are found in Acts of the Apostles
chapter 15 ( in two different forms , the Alexandrian and Western versions ) and also possibly in Paul 's letter to the Galatians chapter 2 . Some scholars
dispute that Galatians 2 is about the Council of Jerusalem ( notably because Galatians 2 describes a private meeting ) while other scholars dispute the
historical reliability of the Acts of the Apostles . Contents ( hide ) 1 Historical background 2 Issues and outcome 3 Historicity 4 Interpreting the Council 's
decision 4.1 Modern interpretation 4.1.
</item 4>

<item 5>
The Council of Jerusalem, usually dated around 48 CE, debated whether Gentile converts had to be circumcised and observe Mosaic law. Following Peter, Paul and
Barnabas, James proposed—and the gathering approved—admitting Gentiles without circumcision, while asking them to avoid idolatry, sexual immorality, blood and
meat from strangled animals. Acts 15 records the decision; whether Galatians 2 describes the same meeting is disputed. Scholars also differ on the
</item 5>

<item 6>
Council of Jerusalem
, Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of Judaism : The Early Roman Period '' , volume 3 , p. 744 ( 2008 ) .
Cambridge University Press . Jump up ^ `` Paul 's account of the Jerusalem Council in Galatians 2 and the account of it recorded in Acts have been considered by
some scholars as being in open contradiction . '' , Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of Judaism : The Early
Roman Period '' , volume 3 , p. 744 ( 2008 ) . Cambridge University Press . Jump up ^ `` There is a very strong case against the historicity of Luke 's account
of the Apostolic Council '' , Esler , `` Community and Gospel in Luke - Acts : The Social and Political Motivations of Lucan Theology '' , p. 97 ( 1989 ) .
Cambridge University Press . Jump up ^ `` The historicity of Luke 's account in Acts 15 has been questioned on a number of grounds . ''
</item 6>

<item 7>
Council of Jerusalem
205 ( 2005 ) . Mohr Siebeck . Jump up ^ `` The present writer accepts its basic historicity , i.e. that there was an event at Jerusalem concerning the matter of
the entry of the Gentiles into the Christian community , but would be circumspect about going much further than that . For a robust defence of its historicity ,
see Bauckham , `` James '' , and the relevant literature cited there. `` , Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of
Judaism : The Early Roman Period '' , volume 3 , p. 744 ( 2008 ) . Cambridge University Press . ^ Jump up to : For a clarification of `` fourfold decree '' vs
`` threefold decree '' , see International Standard Bible Encyclopedia : A-D , 1995 , by Geoffrey W. Bromiley ( `` Apostolic Council '' ) , page 202 . Jump up ^
Bruce M. Metzger , A Textual Commentary on the Greek New Testament , 2nd edn , ( NY : Deutsche Bibelgesellschaft , 1994 ) , 382 .
</item 7>

<item 8>
Council of Jerusalem
No one will pretend that the disciplinary enactments of any council , even though it be one of the undisputed Ecumenical Synods , can be of greater and more
unchanging force than the decree of that first council , held by the Holy Apostles at Jerusalem , and the fact that its decree has been obsolete for centuries
in the West is proof that even Ecumenical canons may be of only temporary utility and may be repealed by disuse , like other laws . '' ^ Hillel the Elder when
asked by a Gentile to teach the whole Torah while standing on one foot cited the negative form of the Golden Rule , also cited in Tobit 4 : 15 . Jesus in
Matthew 7 : 12 , part of the Sermon on the Mount , cited the positive form as summary of the `` Law and Prophets . '' ^ Whether or not Galatians 2 : 1 -- 10 is
a record of the Council of Jerusalem or a different event is not agreed . Paul writes of laying his gospel before the others `` privately , '' not as in a
Council .
</item 8>

<item 9>
The Council of Jerusalem, held around AD 50, addressed whether Gentile converts to Christianity must be circumcised and obey the Mosaic Law. As described in
Acts 15, James’s ruling exempted them from most such requirements, while imposing a limited set of restrictions. Catholics and Orthodox view the meeting as a
forerunner of ecumenical councils. Scholars debate how Acts and Galatians relate and how faithfully Acts records events, though many now accept the council’s
basic historicity.
</item 9>

<item 10>
Council of Jerusalem
^ There are two major versions of Acts : Alexandrian and Western ; with preference generally given to the Alexandrian , see Bruce Metzger 's Textual Commentary
on the Greek New Testament which has for the Western 15 : 2 , `` for Paul spoke maintaining firmly that they should stay as they were when converted ; but those
who had come from Jerusalem ordered them , Paul and Barnabas and certain others , to go up to Jerusalem to the apostles and elders that they might be judged
before them about this question . '' ^ According to Bruce Metzger 's Textual Commentary on the Greek New Testament : `` the Apostolic Decree ( 15.29 , 15.20 ,
21.25 ) ... contain many problems concerning text and exegesis '' ; `` it is possible ... ( fornication means ) marriage within the prohibited Levitical Degrees
( Leviticus 18 : 6 -- 18 ) , which the rabbis described as `` forbidden for porneia '' , or mixed marriages with pagans ( Numbers 25 : 1 ; also compare
2Corinthians 6.14 ) ,
</item 10>

<item 11>
Council of Jerusalem
Council of Jerusalem - wikipedia Council of Jerusalem Jump to : navigation , search This article is about the first century Council of early Christianity . For
other uses , see Jerusalem Council . Council of Jerusalem Date c. 50 Accepted by most Christian denominations Next council Ancient church councils (
pre-ecumenical ) President unspecified , but presumably James the Just and perhaps Simon Peter Topics Controversy of circumcision and the validity of the Law of
Moses . Documents and statements Excerpts from New Testament ( Acts of Apostles and perhaps Epistle to the Galatians ) . Chronological list of Ecumenical
councils Part of a series on Ecumenical councils of the Catholic Church Renaissance depiction of the Council of Trent Antiquity ( c.
</item 11>

<item 12>
Council of Jerusalem
463 ) . Dibelius ' view ( Studies in the Acts of the Apostles ( Engtr 1956 ) , pp. 93 -- 101 ) is that Luke 's treatment is literary - theological and can make
no claim to historical worth. `` , Mounce , `` Apostolic Council '' , in Bromiley ( ed . ) `` The International Standard Bible Encyclopedia '' , volume 1 , p.
200 ( rev . ed. 2001 ) . Wm . B. Eerdmans . Jump up ^ `` There is an increasing trend among scholars toward considering the Jerusalem Council as historical
event . An overwhelming majority identifies the reference to the Jerusalem Council in Acts 15 with Paul 's account in Gal. 2.1 -- 10 , and this accord is not
just limited to the historicity of the gathering alone but extends also to the authenticity of the arguments deriving from the Jerusalem church itself . '' ,
Philip , `` The Origins of Pauline Pneumatology : the Eschatological Bestowal of the Spirit '' , Wissenschaftliche Untersuchungen zum Neuen Testament 2 , Reihe
, p. 205 ( 2005 ) .
</item 12>

<item 13>
Council of Jerusalem
of Pisidia Antioch of Syria Asia Assos Atalia Athens Berea Bithynia Caesarea Cenchrea Chios Cilicia Corinth Cos Creta Cyprus Derbe Ephesus Forum Appii Galatia
Iconium Italy Jerusalem Lycaonia Lystra Macedonia Malta Mytilene Miletus Mysia Neapolis Paphos Pamphilia Patara Perga Philippi Phrygia Pisidia Pontus Ptolemais
Puteoli Regium Rodos Rome Salamis Samos Samothrace Seleucia Syracuse Syria Thessalonica Thyatira Tyre Three Taverns Troas People Aeneas Agabus Agrippa Agrippa
II Ananias ( Judaea ) Ananias ( Damascus ) Ananias ben Nebedeus Apollos Aquila Aristarchus Bar - jesus Barnabas Berenice Blastus Cornelius Demetrius Dionysius
Dorcas Drusilla Ethiopian eunuch Eutychus Felix Festus Gallio Gamaliel James the Just Jason Joseph Barsabbas Judas Barsabbas Judas of Galilee Lucius Luke Lydia
Lysias Manaen ( John ) Mark Mary mother of John Mark Matthias Nicanor Nicholas
</item 13>

<item 14>
Council of Jerusalem
Authorship and development ( show ) Authorship Dating Hebrew canon Old Testament canon New Testament canon Documentary hypothesis Mosaic authorship Pauline
epistles Petrine epistles Johannine works Translations and manuscripts ( show ) Samaritan Torah Dead Sea scrolls Masoretic Text Targumim Peshitta Septuagint
Vulgate Gothic Bible Vetus Latina Luther Bible English Bibles Biblical studies ( show ) Archeology Artifacts Dating Historicity Internal consistency People
Places Names Novum Testamentum Graece Documentary hypothesis Synoptic problem NT textual categories Biblical criticism Historical Textual Source Form Redaction
Canonical Interpretation ( show ) Hermeneutics Pesher Midrash Pardes Allegorical interpretation Literalism Prophecy Inspiration Perspectives ( show ) Gnostic
Islamic Qur'anic Muhammad Inerrancy Infallibility Criticism of the Bible Outline of Bible - related topics Bible book Bible portal The Council of Jerusalem or
Apostolic Council was held in Jerusalem around AD 50 . It is unique among the ancient pre-ecumenical councils in that it is considered by Catholics and Orthodox
to be a prototype and forerunner of the later ecumenical councils and a key part of Christian ethics .
</item 14>

<item 15>
Council of Jerusalem
Jump up ^ Acts 15 : 1 -- 2 Jump up ^ Acts 15 : 5 Jump up ^ Gill , J. , Gill 's Exposition of the Whole Bible http://biblehub.com/commentaries/gill/acts/15.htm
accessed 13 September 2015 Jump up ^ Acts 15 : 18 Jump up ^ Apostolic Presbyterianism -- by William Cunningham and Reg Barrow Jump up ^ Robert McQueen Grant
Augustus to Constantine : the rise and triumph of Christianity in the Roman World Louisville : Westminster John Knox , 2004 , p. iv `` According to Acts 21 : 25
, the elders at Jerusalem were still concerned with observance of them when Paul last '' Jump up ^ Paul Barnett Jesus & the Rise of Early Christianity : A
History of New Testament p. 292 `` He chided Paul later for his failure to require the Gentiles to observe the decree ( Acts 21 : 25 ) .
</item 15>

<item 16>
Council of Jerusalem
He rather attempts to persuade them by appealing to the care they should have for other believers who might not feel so free . From its position of dominance ,
due in part to its leadership by James , the Jerusalem Church suffered first persecution and eventual decline , but never total elimination ( see for example
Orthodox Patriarch of Jerusalem and Jerusalem in Christianity and Pentarchy ) . The question of the relationship with Jews and Jewish Christians continued for
some time , indeed it is still debated today . Modern interpretation ( edit ) Jewish Encyclopedia : New Testament -- Spirit of Jewish Proselytism in
Christianity states : For great as was the success of Barnabas and Paul in the heathen world , the authorities in Jerusalem insisted upon circumcision as the
condition of admission of members into the church , until , on the initiative of Peter , and of James , the head of the Jerusalem church , it was agreed that
acceptance of the Noachian Laws -- namely , regarding avoidance of idolatry , fornication , and the eating of flesh cut from a living animal -- should be
demanded of the heathen desirous of entering the Church .
</item 16>

<item 17>
Council of Jerusalem
This is the reason why this Council was called by Jesus ' apostle James , who , according to Paul 's account in Galatians 2 : 10 concluded that Paul would not
have to demand his men to become circumcised , and according to Luke 's account in Acts 15 : 13 -- 21 , James not only permitted uncircumcised men to remain in
the group , but he said in closing the Council ( Acts 15 : 19 ) `` We should not trouble the Gentiles who are turning to God . '' As for Orthodox Judaism today
, the rabbis do not believe that Gentiles need to be circumcised , unless they wish to convert to Judaism , which is discouraged . Instead , Gentiles need only
follow the Seven Laws of Noah to be assured of a place in the `` World to Come '' .
</item 17>

<item 18>
Council of Jerusalem
At the Council , following advice offered by Simon Peter ( Acts 15 : 7 -- 11 and Acts 15 : 14 ) , Barnabas and Paul gave an account of their ministry among the
gentiles ( Acts 15 : 12 ) , and the apostle James quoted from the words of the prophet Amos ( Acts 15 : 16 -- 17 , quoting Amos 9 : 11 -- 12 ) . James added his
own words to the quotation : `` Known to God from eternity are all His works '' and then submitted a proposal , which was accepted by the Church and became
known as the Apostolic Decree : It is my judgment , therefore , that we should not make it difficult for the Gentiles who are turning to God . Instead we should
write to them , telling them to abstain from food polluted by idols , from sexual immorality , from the meat of strangled animals and from blood . For the law
of Moses has been preached in every city from the earliest times and is read in the synagogues on every Sabbath .
</item 18>

<item 19>
Council of Jerusalem
70 ) . Interpreting the Council 's decision ( edit ) See also : Paul the Apostle and Judaism and Early Christianity Part of a series on Jewish Christianity
Figures Jesus John the Baptist Simon Peter Twelve Apostles James , brother of Jesus Simeon of Jerusalem Jude Paul Ancient groups Ebionites Elcesaites Nazarenes
Pejoratives Judaizers Legalists Pauline Christianity Recent groups Hebrew Christian movement Messianic Judaism Saint Thomas Christians Adversity Split of
Christianity and Judaism Paul and Judaism Marcionism Christian anti-semitism Constantine Writings Gospel of Matthew Epistle of James Clementine Didache Liturgy
of St James Book of Elchasai Jewish -- Christian gospels Gospel of the Ebionites Gospel of the Hebrews Gospel of the Nazarenes Issues Aramaic of Jesus Yeshua (
name ) Council of Jerusalem Expounding of the Law Sabbath Quartodecimanism Noahide laws James 's Apostolic Decree was that most Mosaic law , including the
requirement for circumcision of males , was not obligatory for Gentile converts , possibly in order to make it easier for them to join the movement .
</item 19>

<item 20>
Council of Jerusalem
Paul writes of laying his gospel before the others `` privately '' , not in a Council . It has been argued that Galatians was written as Paul was on his way to
the Council ( see Paul the Apostle ) . Raymond E. Brown in his Introduction to the New Testament argues that they ( Acts 15 and Galatians 2 ) are the same event
but each from a different viewpoint with its own bias . Jump up ^ Jewish Encyclopedia : Circumcision : In Apocryphal and Rabbinical Literature : `` Contact with
Grecian life , especially at the games of the arena ( which involved nudity ) , made this distinction obnoxious to the Hellenists , or antinationalists ; and
the consequence was their attempt to appear like the Greeks by epispasm ( '' making themselves foreskins `` ; I Macc . i . 15 ; Josephus , `` Ant . '' xii. 5 ,
§ 1 ; Assumptio Mosis , viii. ; I Cor . vii. 18 ; Tosef. , Shab . xv. 9 ; Yeb . 72a , b ; Yer .
</item 20>
=== END ITEM id=79ea94185a7944dd ===

=== ITEM id=11c8ea399e0a9264 ===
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
The president is further empowered to grant federal pardons and reprieves , and to convene and adjourn either or both houses of Congress under extraordinary
circumstances . The president directs the foreign and domestic policies of the United States , and takes an active role in promoting his policy priorities to
members of Congress . In addition , as part of the system of checks and balances , Article One of the United States Constitution gives the president the power
to sign or veto federal legislation . Since the office of president was established in 1789 , its power has grown substantially , as has the power of the
federal government as a whole . Through the Electoral College , the registered voters indirectly elect the president and vice president to a four - year term .
This is the only federal election in the United States which is not decided by popular vote . Nine vice presidents became president by virtue of a president 's
intra-term death or resignation . The Twenty - second Amendment precludes any United States citizen from being elected president for a third term .
</item 1>

<item 2>
President of the United States
Administrative powers Suffice it to say that the President is made the sole repository of the executive powers of the United States , and the powers entrusted
to him as well as the duties imposed upon him are awesome indeed . William Rehnquist , Nixon v. General Services Administration , 433 U.S. 425 ( 1977 ) (
dissenting opinion ) The president is the head of the executive branch of the federal government and is constitutionally obligated to `` take care that the laws
be faithfully executed '' . The executive branch has over four million employees , including members of the military . Presidents make numerous executive branch
appointments : an incoming president may make up to 6,000 before taking office and 8,000 more while serving . Ambassadors , members of the Cabinet , and other
federal officers , are all appointed by a president with the `` advice and consent '' of a majority of the Senate . When the Senate is in recess for at least
ten days , the president may make recess appointments . Recess appointments are temporary and expire at the end of the next session of the Senate . The power of
a president to fire executive officials has long been a contentious political issue .
</item 2>

<item 3>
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
</item 3>

<item 4>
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
</item 4>

<item 5>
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
</item 5>

<item 6>
President of the United States
Jump up ^ The informal term POTUS originated in the Phillips Code , a shorthand method created in 1879 by Walter P. Phillips for the rapid transmission of press
reports by telegraph . Jump up ^ The nine vice presidents who succeeded to the presidency upon their predecessor 's death or resignation and finished - out that
unexpired term are John Tyler ( 1841 ) ; Millard Fillmore ( 1850 ) ; Andrew Johnson ( 1865 ) ; Chester A. Arthur ( 1881 ) ; Theodore Roosevelt ( 1901 ) ; Calvin
Coolidge ( 1923 ) ; Harry S. Truman ( 1945 ) ; Lyndon B. Johnson ( 1963 ) ; and Gerald Ford ( 1974 ) . Jump up ^ Foreign - born American citizens who met the
age and residency requirements at the time the Constitution was adopted were also eligible for the presidency . However , this allowance has since become
obsolete . References Jump up ^ `` How To Address The President ; He Is Not Your Excellency Or Your Honor , But Mr. President '' . The New York Times . August 2
, 1891 .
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
Vice President of the United States
Appointer Electoral College Term length 4 years Constituting instrument U.S. Constitution Inaugural holder John Adams ( April 21 , 1789 ) Formation March 4 ,
1789 ( 229 years ago ) ( 1789 - 03 - 04 ) Succession First Salary $230,700 Website WhiteHouse.gov The Vice President of the United States ( informally referred
to as VPOTUS , or Veep ) is a constitutional officer in the legislative branch of the federal government of the United States as the President of the Senate
under Article I , Section 3 , Clause 4 , of the United States Constitution , as well as the second highest executive branch officer , after the President of the
United States . In accordance with the 25th Amendment , he is the highest - ranking official in the presidential line of succession , and is a statutory member
of the National Security Council under the National Security Act of 1947 . As the Senate president , the vice president presides over its deliberations ( or
delegates this task to a member of the Senate ) , but is allowed to vote only when it is necessary to break a tie .
</item 8>

<item 9>
President of the United States
The President of the United States ( POTUS / ˈpoʊtəs / POH - təs ) is the head of state and head of government of the United States of America . The president
directs the executive branch of the federal government and is the commander - in - chief of the United States Armed Forces . In contemporary times , the
president is looked upon as the world 's most powerful political figure and as the leader of the only current global superpower . The role includes
responsibility for the world 's most expensive military that has the second largest nuclear arsenal . The president also leads the nation with the largest
economy by nominal GDP . The president possesses significant domestic and international hard and soft power . Article II of the Constitution establishes the
executive branch of the federal government . It vests the executive power of the United States in the president . The power includes the execution and
enforcement of federal law , alongside the responsibility of appointing federal executive , diplomatic , regulatory and judicial officers , and concluding
treaties with foreign powers with the advice and consent of the Senate .
</item 9>

<item 10>
Vice President of the United States
Senate vice presidential bust collection In fiction Presidents actors Vice Presidents actors Candidates Line of succession U.S. Government Portal Biography
Portal Presidents of the United States Presidential line of succession in the United States of America Vice President ( Mike Pence ) Speaker of the House of
Representatives ( Paul Ryan ) President pro tempore of the Senate ( Orrin Hatch ) Secretary of State ( Mike Pompeo ) Secretary of the Treasury ( Steven Mnuchin
) Secretary of Defense ( Jim Mattis ) Attorney General ( Jeff Sessions ) Secretary of the Interior ( Ryan Zinke ) Secretary of Agriculture ( Sonny Perdue )
Secretary of Commerce ( Wilbur Ross ) Secretary of Labor ( Alex Acosta ) Secretary of Health and Human Services ( Alex Azar ) Secretary of Housing and Urban
Development ( Ben Carson ) Secretary of Transportation ( Elaine Chao ) Secretary of Energy ( Rick Perry ) Secretary of Education ( Betsy DeVos ) Secretary of
Veterans Affairs ( Robert Wilkie ) Secretary of Homeland Security ( Kirstjen Nielsen ) Jump up ^ Although Elaine Chao is the current Secretary of Transportation
, she is not a natural - born citizen ( acquired U.S. citizenship by naturalization ) and thus ineligible for the presidency .
</item 10>

<item 11>
President of the United States
Hayes ( 1877 -- 1881 ) James A. Garfield ( 1881 ) Chester A. Arthur ( 1881 -- 1885 ) Grover Cleveland ( 1885 -- 1889 ) Benjamin Harrison ( 1889 -- 1893 ) Grover
Cleveland ( 1893 -- 1897 ) William McKinley ( 1897 -- 1901 ) Theodore Roosevelt ( 1901 -- 1909 ) William H. Taft ( 1909 -- 1913 ) Woodrow Wilson ( 1913 -- 1921
) Warren G. Harding ( 1921 -- 1923 ) Calvin Coolidge ( 1923 -- 1929 ) Herbert Hoover ( 1929 -- 1933 ) Franklin D. Roosevelt ( 1933 -- 1945 ) Harry S. Truman (
1945 -- 1953 ) Dwight D. Eisenhower ( 1953 -- 1961 ) John F. Kennedy ( 1961 -- 1963 ) Lyndon B.
</item 11>

<item 12>
Vice President of the United States
Vice president of the United States - wikipedia Vice president of the United States Jump to : navigation , search For a list of office - holders , see List of
Vice Presidents of the United States . Vice President of the United States of America Vice Presidential seal Vice Presidential standard Incumbent Mike Pence
since January 20 , 2017 Executive branch of the U.S. government Office of the Vice President Style Mr. Vice President ( Informal ) The Honorable ( Formal ) Mr.
President ( When presiding over Senate ) His Excellency ( In international correspondence ) Member of Cabinet National Security Council President of the U.S.
Senate Residence Number One Observatory Circle Seat Washington , D.C. Appointer Electoral College Term length 4 years Constituting instrument U.S.
</item 12>

<item 13>
President of the United States
Świątczak , Wasilewska , Iwona . `` The Toughest Season in the White House '' : The Rhetorical Presidency and the State of the Union Address , 1953 -- 1992 .
PhD thesis . University of Helsinki , 2014 . ISBN 978 - 951 - 51 - 0248 - 5 . Primary sources Waldman , Michael -- Stephanopoulos , George . My Fellow Americans
: The Most Important Speeches of America 's presidents , from George Washington to George W. Bush . Sourcebooks Trade . 2003 . ISBN 1 - 4022 - 0027 - 7 Jacobs ,
Ron . Interview with Joseph G. Peschek and William Grover , authors of The Unsustainable Presidency , a book offering an analysis of the role the US President
plays in economics and politics External links Wikisource has original text related to this article : President of the United States Wikimedia Commons has media
related to Presidents of the United States . Wikiquote has quotations related to : President of the United States Official `` Executive Office of the President
'' . Retrieved January 21 , 2009 .
</item 13>

<item 14>
President of the United States
President of the United States - wikipedia President of the United States Jump to : navigation , search `` POTUS '' redirects here . For the political talk
radio channel , see P.O.T.U.S. ( Sirius XM ) . For other uses , see President of the United States ( disambiguation ) . For a list , see List of Presidents of
the United States . President of the United States of America Presidential Seal Presidential Standard Incumbent Donald Trump since January 20 , 2017 Executive
Branch of the U.S. Government Executive Office of the President Style Mr. President ( informal ) The Honorable ( formal ) His Excellency ( international
correspondence ) Status Head of State Head of Government Member of Cabinet Domestic Policy Council National Economic Council National Security Council Residence
White House Seat Washington , D.C. Appointer Electoral College of the United States Term length Four years , renewable once ( Amendment XXII ) Constituting
instrument United States Constitution Inaugural holder George Washington Formation March 4 , 1789 ( 229 years ago ) ( 1789 - 03 - 04 ) Salary $400,000 annually
Website whitehouse.gov This article is part of a series on the Politics of the United
</item 14>

<item 15>
President of the United States
A number of presidents have lived for many years after leaving office , and several of them have personally overseen the building and opening of their own
presidential libraries . Some have even made arrangements for their own burial at the site . Several presidential libraries contain the graves of the president
they document , including the Dwight D. Eisenhower Presidential Library , Museum and Boyhood Home in Abilene , Kansas , Richard Nixon Presidential Library and
Museum in Yorba Linda , California , and the Ronald Reagan Presidential Library in Simi Valley , California . These gravesites are open to the general public .
Timeline of presidents Main article : List of Presidents of the United States § Presidents See also Government of the United States portal Curse of Tippecanoe
Imperial Presidency The Imperial Presidency Imperiled presidency List of United States presidential trips Mr. President ( title ) President of the Continental
Congress Presidential $1 Coin Program Presidential M&M 's Second - term curse United States presidential line of succession in fiction Vice President of the
United States White House Office Notes Jump up ^ Donald Trump has announced he will take a salary of only 1 dollar per annum .
</item 15>

<item 16>
President of the United States
The modern presidency holds the president as one of the nation 's premier celebrities . Some argue that images of the presidency have a tendency to be
manipulated by administration public relations officials as well as by presidents themselves . One critic described the presidency as `` propagandized
leadership '' which has a `` mesmerizing power surrounding the office '' . Administration public relations managers staged carefully crafted photo - ops of
smiling presidents with smiling crowds for television cameras . One critic wrote the image of John F. Kennedy was described as carefully framed `` in rich
detail '' which `` drew on the power of myth '' regarding the incident of PT 109 and wrote that Kennedy understood how to use images to further his presidential
ambitions . As a result , some political commentators have opined that American voters have unrealistic expectations of presidents : voters expect a president
to `` drive the economy , vanquish enemies , lead the free world , comfort tornado victims , heal the national soul and protect borrowers from hidden credit -
card fees '' .
</item 16>

<item 17>
President of the United States
In the 20th century , critics charged that too many legislative and budgetary powers that should have belonged to Congress had slid into the hands of presidents
. As the head of the executive branch , presidents control a vast array of agencies that can issue regulations with little oversight from Congress . One critic
charged that presidents could appoint a `` virtual army of ' czars ' -- each wholly unaccountable to Congress yet tasked with spearheading major policy efforts
for the White House '' . Presidents have been criticized for making signing statements when signing congressional legislation about how they understand a bill
or plan to execute it . This practice has been criticized by the American Bar Association as unconstitutional . Conservative commentator George Will wrote of an
`` increasingly swollen executive branch '' and `` the eclipse of Congress '' . According to Article II , Section 3 of the Constitution , the president may
convene either or both houses of Congress . If both houses can not agree on a date of adjournment , the president may appoint a date for Congress to adjourn .
</item 17>

<item 18>
President of the United States
Images of documents written by U.S. presidents Presidents of the United States ( list ) George Washington ( 1789 -- 1797 ) John Adams ( 1797 -- 1801 ) Thomas
Jefferson ( 1801 -- 1809 ) James Madison ( 1809 -- 1817 ) James Monroe ( 1817 -- 1825 ) John Quincy Adams ( 1825 -- 1829 ) Andrew Jackson ( 1829 -- 1837 )
Martin Van Buren ( 1837 -- 1841 ) William Henry Harrison ( 1841 ) John Tyler ( 1841 -- 1845 ) James K. Polk ( 1845 -- 1849 ) Zachary Taylor ( 1849 -- 1850 )
Millard Fillmore ( 1850 -- 1853 ) Franklin Pierce ( 1853 -- 1857 ) James Buchanan ( 1857 -- 1861 ) Abraham Lincoln ( 1861 -- 1865 ) Andrew Johnson ( 1865 --
1869 ) Ulysses S. Grant ( 1869 -- 1877 ) Rutherford B. Hayes ( 1877 -- 1881 ) James A.
</item 18>

<item 19>
Vice President of the United States
Extreme points Islands Mountains peaks ranges Appalachian Rocky National Park Service National Parks Regions East Coast West Coast Great Plains Gulf
Mid-Atlantic Midwestern New England Pacific Central Eastern Northern Northeastern Northwestern Southern Southeastern Southwestern Western Rivers Colorado
Columbia Mississippi Missouri Ohio Rio Grande Yukon Time Water supply and sanitation Politics Federal Executive Cabinet Civil service Executive departments
Executive Office Independent agencies Law enforcement President of the United States Public policy Legislative House of Representatives current members Speaker
Senate current members President pro tempore Vice President Judicial Courts of appeals District courts Supreme Court Law Bill of Rights civil liberties Code of
Federal Regulations Constitution federalism preemption separation of powers Federal Reporter United States Code United States Reports Intelligence Central
Intelligence Agency Defense Intelligence Agency Federal Bureau of Investigation National Geospatial - Intelligence Agency National Reconnaissance Office
National Security Agency Office of the Director of National Intelligence Uniformed Armed Forces Army Marine Corps Navy Air Force Coast Guard National Guard NOAA
Corps Public Health Service Corps 51st state political status of Puerto Rico District of Columbia statehood movement Elections Electoral College Foreign
relations Foreign policy Hawaiian sovereignty movement Ideologies anti-Americanism exceptionalism nationalism Local government Parties Democratic Republican
Third parties Red states and blue states Purple America Scandals State government governor state legislature state court Uncle Sam Economy By sector Agriculture
Banking Communications Energy Insurance Manufacturing Mining
</item 19>

<item 20>
President of the United States
Kennedy ( 1961 -- 1963 ) Lyndon B. Johnson ( 1963 -- 1969 ) Richard Nixon ( 1969 -- 1974 ) Gerald Ford ( 1974 -- 1977 ) Jimmy Carter ( 1977 -- 1981 ) Ronald
Reagan ( 1981 -- 1989 ) George H.W. Bush ( 1989 -- 1993 ) Bill Clinton ( 1993 -- 2001 ) George W. Bush ( 2001 -- 2009 ) Barack Obama ( 2009 -- 2017 ) Donald
Trump ( 2017 -- present ) Presidency timelines Wilson Harding Coolidge Hoover F.D. Roosevelt Truman Eisenhower Kennedy L.B. Johnson Nixon Ford Carter Reagan
G.H.W. Bush Clinton G.W. Bush Obama Trump Book Category Chief executives of the United States Federal President of the United States State governors ( current
list ) Alabama Alaska Arizona Arkansas California list Colorado Connecticut Delaware Florida Georgia Hawaii list Idaho Illinois list Indiana list Iowa list
Kansas Kentucky list Louisiana Maine list Maryland list Massachusetts Michigan list Minnesota list Mississippi Missouri Montana Nebraska list Nevada New
Hampshire list New Jersey list New Mexico list New York list North Carolina list North Dakota list Ohio Oklahoma list Oregon
</item 20>
=== END ITEM id=11c8ea399e0a9264 ===
