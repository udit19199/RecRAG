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

=== ITEM id=632b720ae8ba3a5f ===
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
See also Biblical law directed at non-Jews , Seven Laws of Noah , Biblical law in Christianity , and the Ten Commandments in Christianity . The writer of Acts
gives an account of a restatement by James and the elders in Jerusalem of the contents of the letter on the occasion of Paul 's final Jerusalem visit ,
immediately prior to Paul 's arrest at the temple , recounting : `` When we had come to Jerusalem , the brothers received us gladly . On the following day Paul
went in with us to James , and all the elders were present . '' ( Acts 21 : 17 -- 18 , ESV ) The elders then proceed to notify Paul of what seems to have been a
common concern among Jewish believers , that he was teaching Diaspora Jewish converts to Christianity `` to forsake Moses , telling them not to circumcise their
children or walk according to our customs . '' They remind the assembly that , `` as for the Gentiles who have believed , we have sent a letter with our
judgment that they should abstain from what has been sacrificed to idols , and from blood , and from what has been strangled , and from sexual immorality '' .
</item 1>

<item 2>
Council of Jerusalem
In the view of some scholars , the reminder of James and the elders here is an expression of concern that Paul was not fully teaching the decision of the
Jerusalem Council 's letter to Gentiles , particularly in regard to non-strangled kosher meat , which contrasts with Paul 's advice to Gentiles in Corinth , to
`` eat whatever is sold in the meat markets '' ( 1 Corinthians 10 : 25 ) . Historicity ( edit ) See also : Historical reliability of the Acts of the Apostles
The description of the Apostolic Council in Acts 15 , generally considered the same event described in Galatians 2 , is considered by some scholars to be
contradictory to the Galatians account . The historicity of Luke 's account has been challenged , and was rejected completely by some scholars in the mid to
late 20th century . However , more recent scholarship inclines towards treating the Jerusalem Council and its rulings as a historical event , though this is
sometimes expressed with caution .
</item 2>

<item 3>
Council of Jerusalem
, Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of Judaism : The Early Roman Period '' , volume 3 , p. 744 ( 2008 ) .
Cambridge University Press . Jump up ^ `` Paul 's account of the Jerusalem Council in Galatians 2 and the account of it recorded in Acts have been considered by
some scholars as being in open contradiction . '' , Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of Judaism : The Early
Roman Period '' , volume 3 , p. 744 ( 2008 ) . Cambridge University Press . Jump up ^ `` There is a very strong case against the historicity of Luke 's account
of the Apostolic Council '' , Esler , `` Community and Gospel in Luke - Acts : The Social and Political Motivations of Lucan Theology '' , p. 97 ( 1989 ) .
Cambridge University Press . Jump up ^ `` The historicity of Luke 's account in Acts 15 has been questioned on a number of grounds . ''
</item 3>

<item 4>
Council of Jerusalem
Some of the Pharisees who had become believers insisted that it was `` needful to circumcise them , and to command ( them ) to keep the law of Moses '' ( KJV )
. The primary issue which was addressed related to the requirement of circumcision , as the author of Acts relates , but other important matters arose as well ,
as the Apostolic Decree indicates . The dispute was between those , such as the followers of the `` Pillars of the Church '' , led by James , who believed ,
following his interpretation of the Great Commission , that the church must observe the Torah , i.e. the rules of traditional Judaism , and Paul the Apostle ,
who believed there was no such necessity . ( See also Supersessionism , New Covenant , Antinomianism , Hellenistic Judaism , Paul the Apostle and Judaism . )
</item 4>

<item 5>
Council of Jerusalem
, Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of Judaism : The Early Roman Period '' , volume 3 , p. 744 ( 2008 ) .
Cambridge University Press . Jump up ^ `` However , numerous scholars have challenged the historicity of the Jerusalem Council as related by Acts , Paul 's
presence there in the manner that Luke describes , the issue of idol - food being thrust on Paul 's Gentile mission , and the historical reliability of Acts in
general . '' , Fotopolous , `` Food Offered to Idols in Roman Corinth : a socio - rhetorical reconsideration '' , pp. 181 -- 182 ( 2003 ) . Mohr Siebeck . Jump
up ^ `` Sahlin rejects the historicity of Acts completely ( Der Messias und das Gottesvolk ( 1945 ) ) . Haenchen 's view is that the Apostolic Council `` is an
imaginary construction answering to no historical reality '' ( The Acts of the Apostles ( Engtr 1971 ) , p. 463 ) .
</item 5>

<item 6>
Council of Jerusalem
70 ) . Interpreting the Council 's decision ( edit ) See also : Paul the Apostle and Judaism and Early Christianity Part of a series on Jewish Christianity
Figures Jesus John the Baptist Simon Peter Twelve Apostles James , brother of Jesus Simeon of Jerusalem Jude Paul Ancient groups Ebionites Elcesaites Nazarenes
Pejoratives Judaizers Legalists Pauline Christianity Recent groups Hebrew Christian movement Messianic Judaism Saint Thomas Christians Adversity Split of
Christianity and Judaism Paul and Judaism Marcionism Christian anti-semitism Constantine Writings Gospel of Matthew Epistle of James Clementine Didache Liturgy
of St James Book of Elchasai Jewish -- Christian gospels Gospel of the Ebionites Gospel of the Hebrews Gospel of the Nazarenes Issues Aramaic of Jesus Yeshua (
name ) Council of Jerusalem Expounding of the Law Sabbath Quartodecimanism Noahide laws James 's Apostolic Decree was that most Mosaic law , including the
requirement for circumcision of males , was not obligatory for Gentile converts , possibly in order to make it easier for them to join the movement .
</item 6>

<item 7>
Council of Jerusalem
At the Council , following advice offered by Simon Peter ( Acts 15 : 7 -- 11 and Acts 15 : 14 ) , Barnabas and Paul gave an account of their ministry among the
gentiles ( Acts 15 : 12 ) , and the apostle James quoted from the words of the prophet Amos ( Acts 15 : 16 -- 17 , quoting Amos 9 : 11 -- 12 ) . James added his
own words to the quotation : `` Known to God from eternity are all His works '' and then submitted a proposal , which was accepted by the Church and became
known as the Apostolic Decree : It is my judgment , therefore , that we should not make it difficult for the Gentiles who are turning to God . Instead we should
write to them , telling them to abstain from food polluted by idols , from sexual immorality , from the meat of strangled animals and from blood . For the law
of Moses has been preached in every city from the earliest times and is read in the synagogues on every Sabbath .
</item 7>

<item 8>
Council of Jerusalem
Paul writes of laying his gospel before the others `` privately '' , not in a Council . It has been argued that Galatians was written as Paul was on his way to
the Council ( see Paul the Apostle ) . Raymond E. Brown in his Introduction to the New Testament argues that they ( Acts 15 and Galatians 2 ) are the same event
but each from a different viewpoint with its own bias . Jump up ^ Jewish Encyclopedia : Circumcision : In Apocryphal and Rabbinical Literature : `` Contact with
Grecian life , especially at the games of the arena ( which involved nudity ) , made this distinction obnoxious to the Hellenists , or antinationalists ; and
the consequence was their attempt to appear like the Greeks by epispasm ( '' making themselves foreskins `` ; I Macc . i . 15 ; Josephus , `` Ant . '' xii. 5 ,
§ 1 ; Assumptio Mosis , viii. ; I Cor . vii. 18 ; Tosef. , Shab . xv. 9 ; Yeb . 72a , b ; Yer .
</item 8>

<item 9>
Council of Jerusalem
1 Circumcision 5 See also 6 Footnotes 7 References 8 Further reading 9 External links Historical background ( edit ) See also : Biblical law in Christianity §
History and background , and Circumcision controversy in early Christianity § Jewish background The Council of Jerusalem is generally dated to 48 AD , roughly
15 to 25 years after the crucifixion of Jesus , between 26 and 36 AD . Acts 15 and Galatians 2 both suggest that the meeting was called to debate whether or not
male Gentiles who were converting to become followers of Jesus were required to become circumcised ; circumcision was considered repulsive during the period of
Hellenization of the Eastern Mediterranean . At the time , most followers of Jesus ( which historians refer to as Jewish Christians ) were Jewish by birth and
even converts would have considered the early Christians as a part of Judaism . According to Alister McGrath , the Jewish Christians affirmed every aspect of
the then contemporary Second Temple Judaism with the addition of the belief that Jesus was the Messiah . Unless males were circumcised , they could not be God
's People .
</item 9>

<item 10>
Council of Jerusalem
The council decided that Gentile converts to Christianity were not obligated to keep most of the Law of Moses , including the rules concerning circumcision of
males . The Council did , however , retain the prohibitions on eating blood , meat containing blood , and meat of animals not properly slain , and on
fornication and idolatry , sometimes referred to as the Apostolic Decree or Jerusalem Quadrilateral . Accounts of the council are found in Acts of the Apostles
chapter 15 ( in two different forms , the Alexandrian and Western versions ) and also possibly in Paul 's letter to the Galatians chapter 2 . Some scholars
dispute that Galatians 2 is about the Council of Jerusalem ( notably because Galatians 2 describes a private meeting ) while other scholars dispute the
historical reliability of the Acts of the Apostles . Contents ( hide ) 1 Historical background 2 Issues and outcome 3 Historicity 4 Interpreting the Council 's
decision 4.1 Modern interpretation 4.1.
</item 10>

<item 11>
Council of Jerusalem
^ There are two major versions of Acts : Alexandrian and Western ; with preference generally given to the Alexandrian , see Bruce Metzger 's Textual Commentary
on the Greek New Testament which has for the Western 15 : 2 , `` for Paul spoke maintaining firmly that they should stay as they were when converted ; but those
who had come from Jerusalem ordered them , Paul and Barnabas and certain others , to go up to Jerusalem to the apostles and elders that they might be judged
before them about this question . '' ^ According to Bruce Metzger 's Textual Commentary on the Greek New Testament : `` the Apostolic Decree ( 15.29 , 15.20 ,
21.25 ) . contain many problems concerning text and exegesis '' ; `` it is possible . ( fornication means ) marriage within the prohibited Levitical Degrees (
Leviticus 18 : 6 -- 18 ) , which the rabbis described as `` forbidden for porneia '' , or mixed marriages with pagans ( Numbers 25 : 1 ; also compare
2Corinthians 6.14 ) ,
</item 11>

<item 12>
Council of Jerusalem
He rather attempts to persuade them by appealing to the care they should have for other believers who might not feel so free . From its position of dominance ,
due in part to its leadership by James , the Jerusalem Church suffered first persecution and eventual decline , but never total elimination ( see for example
Orthodox Patriarch of Jerusalem and Jerusalem in Christianity and Pentarchy ) . The question of the relationship with Jews and Jewish Christians continued for
some time , indeed it is still debated today . Modern interpretation ( edit ) Jewish Encyclopedia : New Testament -- Spirit of Jewish Proselytism in
Christianity states : For great as was the success of Barnabas and Paul in the heathen world , the authorities in Jerusalem insisted upon circumcision as the
condition of admission of members into the church , until , on the initiative of Peter , and of James , the head of the Jerusalem church , it was agreed that
acceptance of the Noachian Laws -- namely , regarding avoidance of idolatry , fornication , and the eating of flesh cut from a living animal -- should be
demanded of the heathen desirous of entering the Church .
</item 12>

<item 13>
Council of Jerusalem
No one will pretend that the disciplinary enactments of any council , even though it be one of the undisputed Ecumenical Synods , can be of greater and more
unchanging force than the decree of that first council , held by the Holy Apostles at Jerusalem , and the fact that its decree has been obsolete for centuries
in the West is proof that even Ecumenical canons may be of only temporary utility and may be repealed by disuse , like other laws . '' ^ Hillel the Elder when
asked by a Gentile to teach the whole Torah while standing on one foot cited the negative form of the Golden Rule , also cited in Tobit 4 : 15 . Jesus in
Matthew 7 : 12 , part of the Sermon on the Mount , cited the positive form as summary of the `` Law and Prophets . '' ^ Whether or not Galatians 2 : 1 -- 10 is
a record of the Council of Jerusalem or a different event is not agreed . Paul writes of laying his gospel before the others `` privately , '' not as in a
Council .
</item 13>

<item 14>
Council of Jerusalem
Paul writes of laying his gospel before the others `` privately , '' not as in a Council . It has been argued that Galatians was written as Paul was on his way
to the Council ( see Paul the Apostle ) . Raymond E. Brown in Introduction to the New Testament argues that they are the same event but each from a different
viewpoint with its own bias . ^ Acts 16 says Paul personally circumcised Timothy , even though his father was Greek , because his mother was a Jewish believer ,
i.e. a Jewish Christian . ^ Some took `` freedom in Christ '' to mean lawlessness , for example , Acts 21 : 21 . ^ Possibly a reference to the Ebionites ^ Acts
15 : 19 ^ Hans Conzelmann ^ Christopher Rowland , Christian Origins ( SPCK 1985 ) p. 234 References ( edit ) Jump up ^ Whether or not Galatians 2 : 1 -- 10 is a
record of the Council of Jerusalem or a different event is not agreed . Paul writes of laying his gospel before the others `` privately '' , not in a Council .
</item 14>

<item 15>
Council of Jerusalem
This is the reason why this Council was called by Jesus ' apostle James , who , according to Paul 's account in Galatians 2 : 10 concluded that Paul would not
have to demand his men to become circumcised , and according to Luke 's account in Acts 15 : 13 -- 21 , James not only permitted uncircumcised men to remain in
the group , but he said in closing the Council ( Acts 15 : 19 ) `` We should not trouble the Gentiles who are turning to God . '' As for Orthodox Judaism today
, the rabbis do not believe that Gentiles need to be circumcised , unless they wish to convert to Judaism , which is discouraged . Instead , Gentiles need only
follow the Seven Laws of Noah to be assured of a place in the `` World to Come '' .
</item 15>

<item 16>
Council of Jerusalem
Leadership Apostles Seventy disciples Paul the Apostle Council of Jerusalem Great Commission New Testament Background Gospels Acts Pauline epistles General
epistles Revelation Ante - Nicene Period Judaism split Justin Martyr Ignatius Persecution Fathers Irenaeus Marcionism Canon Tertullian Montanism Origen Late
ancient Constantine Monasticism Councils : Nicaea I Creed Athanasius Arianism Jerome Augustine Constantinople I Ephesus I Chalcedon Eastern Christianity Eastern
Orthodoxy Church of the East Oriental Orthodoxy Chrysostom Nestorianism Iconoclasm Great Schism Fall of Constantinople Armenia Georgia Greece Egypt Syria
Ethiopia Bulgaria Ottoman Empire Russia America Middle Ages Pelagianism Gregory I Celtic Germanic Scandinavian Kievan Rus ' Investiture Anselm Abelard Bernard
of Clairvaux Bogomils Cathars Crusades Waldensians Inquisition Scholasticism Dominic Francis Bonaventure Aquinas Wycliffe Avignon Papal Schism Bohemian
Reformation Hus Conciliarism Catholicism Primacy development Papacy Timeline Lateran IV Trent Counter-Reformation Thomas More Leo X Guadalupe Jesuits Jansenists
Xavier Monastery dissolution Wars Teresa Vatican I and II Modernism Reformation Protestantism
</item 16>

<item 17>
Council of Jerusalem
463 ) . Dibelius ' view ( Studies in the Acts of the Apostles ( Engtr 1956 ) , pp. 93 -- 101 ) is that Luke 's treatment is literary - theological and can make
no claim to historical worth. `` , Mounce , `` Apostolic Council '' , in Bromiley ( ed . ) `` The International Standard Bible Encyclopedia '' , volume 1 , p.
200 ( rev . ed. 2001 ) . Wm . B. Eerdmans . Jump up ^ `` There is an increasing trend among scholars toward considering the Jerusalem Council as historical
event . An overwhelming majority identifies the reference to the Jerusalem Council in Acts 15 with Paul 's account in Gal. 2.1 -- 10 , and this accord is not
just limited to the historicity of the gathering alone but extends also to the authenticity of the arguments deriving from the Jerusalem church itself . '' ,
Philip , `` The Origins of Pauline Pneumatology : the Eschatological Bestowal of the Spirit '' , Wissenschaftliche Untersuchungen zum Neuen Testament 2 , Reihe
, p. 205 ( 2005 ) .
</item 17>

<item 18>
Council of Jerusalem
205 ( 2005 ) . Mohr Siebeck . Jump up ^ `` The present writer accepts its basic historicity , i.e. that there was an event at Jerusalem concerning the matter of
the entry of the Gentiles into the Christian community , but would be circumspect about going much further than that . For a robust defence of its historicity ,
see Bauckham , `` James '' , and the relevant literature cited there. `` , Paget , `` Jewish Christianity '' , in Horbury , et al. , `` The Cambridge History of
Judaism : The Early Roman Period '' , volume 3 , p. 744 ( 2008 ) . Cambridge University Press . ^ Jump up to : For a clarification of `` fourfold decree '' vs
`` threefold decree '' , see International Standard Bible Encyclopedia : A-D , 1995 , by Geoffrey W. Bromiley ( `` Apostolic Council '' ) , page 202 . Jump up ^
Bruce M. Metzger , A Textual Commentary on the Greek New Testament , 2nd edn , ( NY : Deutsche Bibelgesellschaft , 1994 ) , 382 .
</item 18>

<item 19>
Council of Jerusalem
Council of Jerusalem - wikipedia Council of Jerusalem Jump to : navigation , search This article is about the first century Council of early Christianity . For
other uses , see Jerusalem Council . Council of Jerusalem Date c. 50 Accepted by most Christian denominations Next council Ancient church councils (
pre-ecumenical ) President unspecified , but presumably James the Just and perhaps Simon Peter Topics Controversy of circumcision and the validity of the Law of
Moses . Documents and statements Excerpts from New Testament ( Acts of Apostles and perhaps Epistle to the Galatians ) . Chronological list of Ecumenical
councils Part of a series on Ecumenical councils of the Catholic Church Renaissance depiction of the Council of Trent Antiquity ( c.
</item 19>

<item 20>
Council of Jerusalem
and development ( show ) Authorship Dating Hebrew canon Old Testament canon New Testament canon Documentary hypothesis Mosaic authorship Pauline epistles
Petrine epistles Johannine works Translations and manuscripts ( show ) Samaritan Torah Dead Sea scrolls Masoretic Text Targumim Peshitta Septuagint Vulgate
Gothic Bible Vetus Latina Luther Bible English Bibles Biblical studies ( show ) Archeology Artifacts Dating Historicity Internal consistency People Places Names
Novum Testamentum Graece Documentary hypothesis Synoptic problem NT textual categories Biblical criticism Historical Textual Source Form Redaction Canonical
Interpretation ( show ) Hermeneutics Pesher Midrash Pardes Allegorical interpretation Literalism Prophecy Inspiration Perspectives ( show ) Gnostic Islamic
Qur'anic Muhammad Inerrancy Infallibility Criticism of the Bible Outline of Bible - related topics Bible book Bible portal The Council of Jerusalem or Apostolic
Council was held in Jerusalem around AD 50 . It is unique among the ancient pre-ecumenical councils in that it is considered by Catholics and Orthodox to be a
prototype and forerunner of the later ecumenical councils and a key part of Christian ethics .
</item 20>
=== END ITEM id=632b720ae8ba3a5f ===

=== ITEM id=95c85bc8231d1850 ===
Gold sentences and facts:
Sentence 0: Rose Stagg ( Valene Kane ) , a woman who had a sexual relationship with Paul whilst at university . During a night of passion , Paul tried to strangle her to death . As the Belfast Strangler comes to the attention of the public , Stagg notices the similarities and contacts her close friend Reed Smith . Her husband was unaware the attack had taken place . She is later kidnapped and held captive by Spector . She is later found unconscious in a car trunk . During series three , Stagg reveals that her sexual relationship with Paul was entirely consensual , and that , during sex , he strangled her so aggressively she had to be revived .
  Fact 0.0: Rose Stagg (played by Valene Kane) had a sexual relationship with Paul while at university.
  Fact 0.1: During a night of passion, Paul tried to strangle Rose Stagg to death.
  Fact 0.2: As the Belfast Strangler comes to the attention of the public, Rose Stagg notices the similarities.
  Fact 0.3: Rose Stagg contacts her close friend Reed Smith.
  Fact 0.4: Rose Stagg's husband was unaware the attack had taken place.
  Fact 0.5: Rose Stagg is later kidnapped and held captive by Spector.
  Fact 0.6: Rose Stagg is later found unconscious in a car trunk.
  Fact 0.7: During series three, Rose Stagg reveals that her sexual relationship with Paul was entirely consensual.
  Fact 0.8: During sex, Paul strangled Rose Stagg so aggressively that she had to be revived.
Sentence 1: Actor Character Series 1 Series 2 Series 3 Total Appearances 5 6 7 8 9 10 11 12 13 14 15 16 17 Gillian Anderson DSI Stella Gibson 17 Jamie Dornan Paul Spector 17 John Lynch ACC Jim Burns 17 Aisling Franciosi Katie Benedetto N / A 16 Bronagh Waugh Sally Ann Spector N / A 15 Niamh McGrady PC Danielle Ferrington N / A N / A 15 Stuart Graham DCI Matthew Eastwood N / A N / A N / A 13 Bronágh Taggart DC Gail McNally N / A 12 Valene Kane Rose Stagg N / A N / A N / A N / A 11 Emmett J. Scanlan DC Glen Martin N / A N / A N / A 10 Archie Panjabi Prof. Reed Smith N / A N / A 9 Richard Clements DC Rick Turner N / A N / A N / A N / A 9 Colin Morgan DS Tom Anderson N / A 9 Karen Hassan Annie Brawley N / A N / A N / A N / A 8 Jonjo O'Neill Tom Stagg N / A N / A N / A 7 Nick Lee Ned Callan N / A N / A N / A 6 Brian Milligan James Tyler N / A N / A N / A 6 Seainin Brennan Liz Tyler N / A N / A N / A N / A 5 Ben Peel DS James Olson N / A N / A 5 Ian McElhinney Morgan Monroe N / A N / A 5 Aidan McArdle Sean Healy N / A 5 Ruth Bradley Wallace N / A 5 Michael McElhatton DI Rob Breedlove N / A Frank McCusker DCI Garrett Brink N / A N / A Aisling Bea Kiera Sheridan N / A N / A Barry Ward Dr. Patrick Spencer N / A N / A Krister Henriksson Dr. August Larson N / A Laura Donnelly Sarah Kay N / A N / A Richard Coyle Dr. Joe O'Donnell N / A N / A N / A Denise Gough Dr. Alison Walden N / A N / A Seán McGinley Fr . Peter Jensen N / A N / A Genevieve O'Reilly DCI Joan Kinkead N / A N / A Martin McCann David Alvarez N / A N / A
  Fact 1.0: The cast table lists each actor's character and appearances across series one to three, with episode numbers 5 to 17 as column headers.
  Fact 1.1: Gillian Anderson plays DSI Stella Gibson, with 17 total appearances.
  Fact 1.2: Jamie Dornan plays Paul Spector, with 17 total appearances.
  Fact 1.3: John Lynch plays ACC Jim Burns, with 17 total appearances.
  Fact 1.4: Aisling Franciosi plays Katie Benedetto, with 16 total appearances.
  Fact 1.5: Bronagh Waugh plays Sally Ann Spector, with 15 total appearances.
  Fact 1.6: Niamh McGrady plays PC Danielle Ferrington, with 15 total appearances.
  Fact 1.7: Stuart Graham plays DCI Matthew Eastwood, with 13 total appearances.
  Fact 1.8: Bronágh Taggart plays DC Gail McNally, with 12 total appearances.
  Fact 1.9: Valene Kane plays Rose Stagg, with 11 total appearances.
  Fact 1.10: Emmett J. Scanlan plays DC Glen Martin, with 10 total appearances.
  Fact 1.11: Archie Panjabi plays Prof. Reed Smith, with 9 total appearances.
  Fact 1.12: Richard Clements plays DC Rick Turner, with 9 total appearances.
  Fact 1.13: Colin Morgan plays DS Tom Anderson, with 9 total appearances.
  Fact 1.14: Karen Hassan plays Annie Brawley, with 8 total appearances.
  Fact 1.15: Jonjo O'Neill plays Tom Stagg, with 7 total appearances.
  Fact 1.16: Nick Lee plays Ned Callan, with 6 total appearances.
  Fact 1.17: Brian Milligan plays James Tyler, with 6 total appearances.
  Fact 1.18: Seainin Brennan plays Liz Tyler, with 5 total appearances.
  Fact 1.19: Ben Peel plays DS James Olson, with 5 total appearances.
  Fact 1.20: Ian McElhinney plays Morgan Monroe, with 5 total appearances.
  Fact 1.21: Aidan McArdle plays Sean Healy, with 5 total appearances.
  Fact 1.22: Ruth Bradley plays Wallace, with 5 total appearances.
  Fact 1.23: Michael McElhatton plays DI Rob Breedlove.
  Fact 1.24: Frank McCusker plays DCI Garrett Brink.
  Fact 1.25: Aisling Bea plays Kiera Sheridan.
  Fact 1.26: Barry Ward plays Dr. Patrick Spencer.
  Fact 1.27: Krister Henriksson plays Dr. August Larson.
  Fact 1.28: Laura Donnelly plays Sarah Kay.
  Fact 1.29: Richard Coyle plays Dr. Joe O'Donnell.
  Fact 1.30: Denise Gough plays Dr. Alison Walden.
  Fact 1.31: Seán McGinley plays Fr. Peter Jensen.
  Fact 1.32: Genevieve O'Reilly plays DCI Joan Kinkead.
  Fact 1.33: Martin McCann plays David Alvarez.

Retrieved items:
<item 1>
List of The Fall characters
`` BBC Two Sets Premiere Date For ' The Fall ' '' . TVWise . Retrieved 1 May 2013 . External links ( edit ) The Fall at BBC Programmes The Fall on RTÉ The Fall
on Netflix The Fall on IMDb The Fall at Rotten Tomatoes The Fall Trailer at ZDF Enterprises The Fall on Facebook Retrieved from ``
https://en.wikipedia.org/w/index.php?title=List_of_The_Fall_characters&oldid=811099612 '' Categories : Lists of drama television characters Lists of British
television series characters Lists of Irish television series characters Hidden categories : Use dmy dates from January 2017 Use British English from January
2017 BBC programme ID not in Wikidata Talk Contents About Wikipedia Add links This page was last edited on 19 November 2017 , at 14 : 36 . About Wikipedia
</item 1>

<item 2>
When Calls the Heart
He later tells her that his son died , as well as his wife . However , his wife , Nora , comes to confront him in season 2 's `` Heart 's Desire . '' Henry
Gowen is a cold , cynical man who formerly owned the coal mine . After the mine was shut down , Henry became the mayor of Hope Valley and still creates a cold ,
cynical presence whenever people are around him . Henry is highly disliked and feared in the town . He frequently uses bribery to get what he wants , which is
never for the good of the town . Rosemary `` Rosie '' LeVeaux Coulter is a flamboyant , enthusiastic actress from New York . She was briefly engaged to Jack
Thornton , but they both realized that it would n't work out . Rosie immediately disliked Elizabeth and viewed her as `` the competition , '' but eventually
came to really care about Elizabeth , even if she has a hard time showing it . At the beginning of season 2 , Rosemary began working at the cafe with Abigail
and the two quickly became friends . Spending time with Abigail helped tone down some of Rosemary 's enthusiasm and made her a more likable person .
</item 2>

<item 3>
List of The Fall characters
Gibson relies on her heavily during the investigative process . Rose Stagg ( edit ) Rose Stagg ( Valene Kane ) , a woman who had a sexual relationship with Paul
whilst at university . During a night of passion , Paul tried to strangle her to death . As the Belfast Strangler comes to the attention of the public , Stagg
notices the similarities and contacts her close friend Reed Smith . Her husband was unaware the attack had taken place . She is later kidnapped and held captive
by Spector . She is later found unconscious in a car trunk . During series three , Stagg reveals that her sexual relationship with Paul was entirely consensual
, and that , during sex , he strangled her so aggressively she had to be revived . DC Glen Martin ( edit ) DC Glen Martin ( Emmett Scanlan ) , a capable
detective with a somewhat boyish attitude towards his work . Martin is an invaluable member of Gibson 's team and , during series two , takes on a more
prominent role in the decision making process . He is partnered with DC Gail McNally , and is fiercely protective of her , though not to a fault .
</item 3>

<item 4>
When Calls the Heart
Rosemary even came to like Elizabeth , even if only on an acquaintance level . Truthfully , she cares about everyone in Hope Valley , especially Lee , with whom
she shares an mutual attraction . When Rosie is not spending time with Lee , talking to Abigail , or dreaming about the glamorous life of an actress , she can
often be found somewhere writing her weekly advice column for Hope Valley 's newspaper ! In season 3 , Rosemary 's friendship with Elizabeth deepened . Instead
of viewing her as an adversary , she finds a friend in Elizabeth . Throughout season 3 , Rosemary 's relationship with Lee becomes more romantic . In `` Heart
Of A Hero , '' seeing that Lee needs to spend more time at the sawmill to help the new settlers find jobs , Rosemary tells Lee that the theatre does n't have to
be built . He insists , but she says how important his job is . He smiles and tells her he will one day build her theatre , telling her that she is `` the best
part of his life . '' The couple shares in their first kiss . In `` A Gentle Heart , '' Lee is injured .
</item 4>

<item 5>
When Calls the Heart
She has a daughter Rosaleen . In season 1 's `` A Telling Silence , '' Rosaleen has trouble in school because she misses her father so much . When she runs away
, Elizabeth finds her in the mine , feeling guilty that she did n't bring her father his lunch the day of the disaster because she wanted to play with a friend
instead . She fears her mother will blame her , but Elizabeth convinces her that Molly will `` say that she loves her more than life itself . '' Molly is
reunited with her daughter , to the joy of the town 's people . In season 2 's `` With All My Heart , '' Lee feels it 's time to `` play hard to get '' with
Rosemary , so he enlists help from Molly . She pretends to be interested in him romantically . This ploy works and Rosemary admits that she does in fact like
him . Molly is a kind woman and was among the first to welcome Elizabeth to town . Clara Stanton is the wife of Abigail 's late son Peter , and is a sweet ,
quiet , and sensitive young woman .
</item 5>

<item 6>
List of The Fall characters
List of the Fall characters - wikipedia List of the Fall characters Jump to : navigation , search The Fall , starring Gillian Anderson , is a British - Irish
drama series produced by Artists Studio and created by Allan Cubitt . It premiered in the Republic of Ireland at 21 : 30 on 12 May 2013 , and in the UK on BBC
Two at 21 : 00 on 13 May 2013 . The series features Jamie Dornan , with John Lynch , Bronagh Waugh , Stuart Graham , and Niamh McGrady . Contents ( hide ) 1
Cast overview 2 Main characters 2.1 Det . Supt . Stella Gibson 2.2 Peter Paul Spector 2.3 Asst . Ch . Constable Jim Burns 2.4 Katie Benedetto 2.5 Sally Ann
Spector 2.6 PC Danielle Ferrington 2.7 Det . Ch . Insp . Matthew Eastwood 2.8 DC Gail McNally 2.9 Rose Stagg 2.10 DC Glen Martin 2.11 Professor Reed Smith 2.12
DC Rick Turner 2.13 Det .
</item 6>

<item 7>
List of The Fall characters
Asst . Ch . Constable Jim Burns ( edit ) ACC Jim Burns ( John Lynch ) , the Assistant Chief Constable of the PSNI in charge of operations , and the Gold
Commander of Musicman . Burns had an affair with Stella several years previously , and , despite being married , still appears to be infatuated with her . He 's
a skilled officer and knows how to balance politics and police - work . He is initially hesitant about linking the murders , but later provides the
investigation with all the resources it requires . He is , at first , believed to be linked to the PSNI corruption scandal , though this is later disproved .
During series 2 , his lust for Stella becomes more apparent when he attempts to force himself on her whilst drunk . This drinking continues into series three ,
and he resigns his commission during the series finale . Katie Benedetto ( edit ) Katerina `` Katie '' Benedetto ( Aisling Franciosi ) , a 15 - year - old
schoolgirl . She babysits the Spectors ' children and - over the course of doing so - develops an affinity for Paul Spector .
</item 7>

<item 8>
Republic of Doyle
Jake realizes he has other problems too ; his mischievous older brother , Christian makes an unexpected visit to his house , greeting him in the kitchen . After
Christian offends Jake , their relationship swiftly intensifies . The last episode of the season shows the characters ' struggle to keep their republic strong
as their relationships fall apart . Season two ( edit ) Season Two begins with Rose , Mal 's partner , dealing with the consequences of his recent heart attack
. Meanwhile , Jake and Leslie take initiatives to move past the hiccups in their relationship and move on from one another . Tinny , Jake 's niece , embarks on
an investment in order to raise personal funds , meanwhile , Mal discovers a secret that Rose has kept from him ; her mother stole her engagement ring . Jake
learns what Leslie sees their relationship as . As the season progresses , so does Tinny 's income business along with the amount of friends she makes . Jake as
well as the viewers are introduced to Allison , the crown attorney . Meanwhile , Mal and Rose experience issues in their marriage but are quickly able to
recover and move forward .
</item 8>

<item 9>
List of The Fall characters
After leaving Paul for a short time , believing he slept with Katie , the two reconcile and she flees Ireland with him . In series 2 , they return . Sally Ann
is pregnant with her third child , though she suffers a miscarriage . Following her arrest for assisting an offender , Sally attempts to kill her children . Pc
Danielle Ferrington ( edit ) PC Danielle Ferrington ( Niamh McGrady ) , a Police Constable first seen attending a breaking and entering call at Sarah Kay 's
home . She blames herself for Kay 's murder and tells Gibson this , resulting in her being recruited by Stella to work with Operation Musicman . Dani is a
skilled investigator , and proves herself invaluable to the team . She speaks openly of her homosexuality to bisexual Gibson , and as a result the two develop
both a professional and a personal bond . She later returns to patrol , believing she can do the most good on the street . It is in this capacity that she is
involved in a gunfight with Spector and , following her suspension from front - line duty , is re-recruited by Stella . Det . Ch . Insp .
</item 9>

<item 10>
List of The Fall characters
Ch . Insp . Joan Kinkead 2.33 David Alvarez 3 References 4 External links Cast overview ( edit ) Actor Character Series 1 Series 2 Series 3 Total Appearances 5
6 7 8 9 10 11 12 13 14 15 16 17 Gillian Anderson DSI Stella Gibson 17 Jamie Dornan Paul Spector 17 John Lynch ACC Jim Burns 17 Aisling Franciosi Katie Benedetto
N / A 16 Bronagh Waugh Sally Ann Spector N / A 15 Niamh McGrady PC Danielle Ferrington N / A N / A 15 Stuart Graham DCI Matthew Eastwood N / A N / A N / A 13
Bronágh Taggart DC Gail McNally N / A 12 Valene Kane Rose Stagg N / A N / A N / A N / A 11 Emmett J. Scanlan DC Glen Martin N / A N / A N / A 10 Archie Panjabi
Prof.
</item 10>
=== END ITEM id=95c85bc8231d1850 ===

=== ITEM id=e077139fd81de25a ===
Gold sentences and facts:
Sentence 0:  Jan Kodeš and Margaret Court won the singles titles.
  Fact 0.0: Jan Kodeš won the singles titles.
  Fact 0.1: Margaret Court won the singles titles.
Sentence 1:  She is currently a Christian minister in Perth, Western Australia.
  Fact 1.0: A woman referred to in this sentence is currently a Christian minister.
  Fact 1.1: The Christian minister referred to in this sentence is based in Perth, Western Australia.

Retrieved items:
<item 1>
Martin Legner
Martin Legner (born December 17, 1961 in Tyrol) is a professional Austrian wheelchair tennis player who has been ranked number one for wheelchair doubles.

 Legner has won the Australian Open doubles title four times with Robin Ammerlaan since 2000, and has won eight doubles titles.

 Six of them are Australian Open Titles, the other two being French Open titles.

 He has won one French Open and one Australian Open singles title.

 He has represented his country at every Summer Paralympics since 1992, and has competed in both singles and doubles at all of those Games.

 His favorite surfaces are clay and hard court.

 As of April 7, 2007 his highest singles rank was number three.

 Also of that date, he was ranked number six for singles and doubles.

 His wheelchair is manufactured by Kronbickler.

 Legner is a fan of Bob Marley, and listens to his music aside from tennis.
</item 1>

<item 2>
1972 French Open – Men's Singles
Jan Kodes was the two-time defending champion, but lost in the quarterfinals to Patrick Proisy.
</item 2>

<item 3>
1970 French Open
The 1970 French Open was a tennis tournament that was held at the Stade Roland Garros in Paris in France from 25 May through 7 June 1970.

 It was the 69th edition of the French Open, the 40th to be open to foreign competitors, and the second Grand Slam of the year.

 Jan Kodeš and Margaret Court won the singles titles.
</item 3>

<item 4>
Jorge Lozano
In Davis Cup play, represented Mexico for 15 years, 1981–1995, won 12 doubles matches, and lost 12 as well.

 He lost 11 singles matches, and won 8, making his overall win / loss record at the Davis Cup 20–23.

 Lozano won his first title at Forest Hills in 1988, with his partner Todd Witsken, and won his last at Athens in 1993.

 He resides in Guadalajara, Mexico where he directs a tennis academy for kids and also coaches the men and women tennis team at the University Tec de Monterrey.

 He is currently the captain of the Mexican Davis Cup Team.
</item 4>

<item 5>
Jorge Lozano
Jorge Lozano (born 17 May 1963 in San Luis Potosí) is a retired professional tennis player from Mexico.

 He reached his highest doubles ranking of World No. 4 in August 1988.

 His highest singles ranking was World No. 51, achieved the following month.

 During his career, he won two mixed doubles titles at the French Open: in 1990 with Arantxa Sánchez, and in 1988 with Lori McNeil.

 He reached the round of 16 in singles at the 1988 US Open and also the semifinal in doubles that same year.

 Qualified twice for the Doubles Masters at the Royal Albert Hall in London and reached the semifinals in 1988.

 In his career, he won nine doubles titles, but no singles titles.

 He turned professional in 1986, and in his career, he won $U.S.739,424 in prize money.

 He was the first player to be beaten by Pete Sampras in the main draw of a Grand Slam tournament, at the French Open in 1989.
</item 5>

<item 6>
1977 Italian Open (tennis)
The 1977 Italian Open was a combined men's and women's tennis tournament that was played by men on outdoor clay courts at the Foro Italico in Rome, Italy.

 The men's tournament was part of the Colgate-Palmolive Grand Prix circuit while the women's tournament was part of the Colgate Series.

 The tournament was held from 16 May through 22 May 1977.

 The singles titles were won by eight-seeded Vitas Gerulaitis and fifth-seeded Janet Newberry who earned $21,000 and $6,000 first-prize money respectively.

 Gerulaitis competed despite being contracted to play for the Indiana Loves World Team Tennis (WTT) franchise and was fined $19,000 for failing to play Björn
Borg in the weekend of the final.
</item 6>

<item 7>
1982 Donnay Indoor Championships
The 1982 Donnay Indoor Championships was a men's tennis tournament played on indoor carpet courts in Brussels in Belgium the event was part of the 1982 Volvo
Grand Prix.

 The tournament was held from 8 March through 14 March 1982.

 Third-seeded Vitas Gerulaitis won the singles title.
</item 7>

<item 8>
1996 Nottingham Open – Singles
Javier Frana was the defending champion but lost in the first round to Marc-Kevin Goellner.
</item 8>

<item 9>
Margaret Court
Margaret Court {'1': ", '2': ", '3': ", '4': "} (née Smith; born 16 July 1942), also known as Margaret Smith Court, is a retired Australian tennis player and
former world No. 1.

 She is currently a Christian minister in Perth, Western Australia.

 In tennis, she amassed more major titles than any other player in history.
</item 9>

<item 10>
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
</item 10>

<item 11>
1996 IPB Czech Indoor – Doubles
Jonas Björkman and Javier Frana was the defending champions but did not compete that year.
</item 11>

<item 12>
2001 Milan Indoor – Singles
Marc Rosset was the defending champion at the Milan Indoor tennis tournament but lost in the second round to Greg Rusedski.
</item 12>

<item 13>
1982 French Open – Men's Doubles
The Men's Doubles tournament at the 1982 French Open was held from 24 May until 6 June 1982 on the outdoor clay courts at the Stade Roland Garros in Paris,
France.

 Sherwood Stewart and Ferdi Taygan won the title, defeating Hans Gildemeister and Belus Prajoux in the final.
</item 13>

<item 14>
2016 Dubai Tennis Championships – Women's Doubles
Tímea Babos and Kristina Mladenovic were the defending champions, but chose not to compete together.

 Babos played alongside Julia Görges, but lost in the semifinals to Caroline Garcia and Mladenovic.

<br>
</item 14>

<item 15>
Marc Rosset
Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at
the 1992 Olympic Games.

 He also won one Grand Slam doubles title at the French Open in 1992 partnering compatriot Jakob Hlasek.
</item 15>

<item 16>
Graph query row:
person: Margaret Court
relationship: AWARDED
connected_entity: singles titles
residence_city: Perth
</item 16>

<item 17>
Michael Venus (tennis)
Michael Venus (born 16 October 1987) is a New Zealand professional tennis player.

 He reached a career high singles ranking of 274 in July 2011, but is much better known as a leading doubles player with a huge serve.

 His highest ranking in this discipline is 12, gained in July 2017.

 He won the final of the 2017 French Open partnering with American Ryan Harrison, and followed that with a runner-up finish in the 2017 US Open mixed doubles
with Chan Hao-ching of Chinese Taipei as his partner.
</item 17>

<item 18>
1995 Gerry Weber Open
The 1995 Gerry Weber Open was a men's tennis tournament played on outdoor grass courts.

 It was the 3rd edition of the Gerry Weber Open, and was part of the World Series of the 1995 ATP Tour.

 It took place at the Gerry Weber Stadion in Halle, North Rhine-Westphalia, Germany, from 19 June through 26 June 1995.

 Marc Rosset won the singles title.
</item 18>

<item 19>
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
</item 19>

<item 20>
1990 Stockholm Open – Doubles
Jorge Lozano and Todd Witsken were the defending champions, but lost in the quarterfinals this year.
</item 20>
=== END ITEM id=e077139fd81de25a ===

=== ITEM id=f76842a715aa7e37 ===
Gold sentences and facts:
Sentence 0: With the Intertropical Convergence Zone ( ITCZ ) swinging northward over West Africa from the Southern Hemisphere in April , heavy showers coming from pre-monsoonal convective clouds mainly in the form of squall lines also known as the north easterlies formed mainly as a result of the interactions of the two dominant airmasses in Nigeria known as the Maritime tropical ( south westerlies ) and the Continental tropical ( north easterlies ) , begins in central Nigeria while the Monsoons from the south atlantic ocean arrives in central Nigeria in July bringing with it high humidity , heavy cloud cover and heavy rainfall which can be daily occurrence lasting till September when the monsoons gradually begin retreating southward to the southern part of Nigeria. Rainfall totals in central Nigeria varies from 1,100 mm ( 43.3 in ) in the lowlands of the river Niger Benue trough to over 2,000 mm ( 78.7 in ) along the south western escarpment of the Jos Plateau .
  Fact 0.0: The Intertropical Convergence Zone (ITCZ) swings northward over West Africa from the Southern Hemisphere in April.
  Fact 0.1: In April, heavy showers come from pre-monsoonal convective clouds, mainly in the form of squall lines.
  Fact 0.2: The squall lines are also known as the north easterlies.
  Fact 0.3: The north easterlies formed mainly as a result of the interactions of the two dominant airmasses in Nigeria.
  Fact 0.4: The two dominant airmasses in Nigeria are the Maritime tropical (south westerlies) and the Continental tropical (north easterlies).
  Fact 0.5: The pre-monsoonal showers begin in central Nigeria.
  Fact 0.6: The monsoons from the South Atlantic Ocean arrive in central Nigeria in July.
  Fact 0.7: The monsoons bring high humidity, heavy cloud cover and heavy rainfall to central Nigeria in July.
  Fact 0.8: The rainfall from the monsoons can be a daily occurrence in central Nigeria.
  Fact 0.9: The monsoon rainfall in central Nigeria lasts until September.
  Fact 0.10: The monsoons gradually begin retreating southward to the southern part of Nigeria when September arrives.
  Fact 0.11: Rainfall totals in central Nigeria vary from 1,100 mm (43.3 in) in the lowlands of the river Niger Benue trough.
  Fact 0.12: Rainfall totals in central Nigeria reach over 2,000 mm (78.7 in) along the south western escarpment of the Jos Plateau.

Retrieved items:
<item 1>
Geography of Nigeria
With the Intertropical Convergence Zone ( ITCZ ) swinging northward over West Africa from the Southern Hemisphere in April , heavy showers coming from
pre-monsoonal convective clouds mainly in the form of squall lines also known as the north easterlies formed mainly as a result of the interactions of the two
dominant airmasses in Nigeria known as the Maritime tropical ( south westerlies ) and the Continental tropical ( north easterlies ) , begins in central Nigeria
while the Monsoons from the south atlantic ocean arrives in central Nigeria in July bringing with it high humidity , heavy cloud cover and heavy rainfall which
can be daily occurrence lasting till September when the monsoons gradually begin retreating southward to the southern part of Nigeria. Rainfall totals in
central Nigeria varies from 1,100 mm ( 43.3 in ) in the lowlands of the river Niger Benue trough to over 2,000 mm ( 78.7 in ) along the south western escarpment
of the Jos Plateau . The Sahel climate or tropical dry climate , is the predominant climate type in the northern part of Nigeria . Annual rainfall totals are
lower compared to the southern and central part of Nigeria .
</item 1>

<item 2>
Geography of Nigeria
Geography of Nigeria - wikipedia Geography of Nigeria Jump to : navigation , search Location of Nigeria Nigeria map of Köppen climate classification . Satellite
image of Nigeria Nigeria is a country in West Africa . Nigeria shares land borders with the Republic of Benin in the west , Chad and Cameroon in the east , and
Niger in the north . Its coast lies on the Gulf of Guinea in the south and it borders Lake Chad to the northeast . Noted geographical features in Nigeria
include the Adamawa highlands , Mambilla Plateau , Jos Plateau , Obudu Plateau , the Niger River , River Benue and Niger Delta . Nigeria is found in the Tropics
, where the climate is seasonally damp and very humid . Nigeria is affected by four climate types ; these climate types are distinguishable , as one moves from
the southern part of Nigeria to the northern part of Nigeria through Nigeria 's middle belt . Contents ( hide ) 1 Climate types found in Nigeria 2 Seasons 3
Trade winds 3.1 Tropical maritime airmass 3.2 Tropical continental airmass 3.2.
</item 2>

<item 3>
Geography of Nigeria
The northward retreat of the tropical continental airmass ( CT ) , is caused by the sun 's northward shift from the tropic of capricorn in the southern
hemisphere to the tropic of cancer in the northern hemisphere . This shift begins from February and ends in June , when the sun is fully overhead , at the
tropic of cancer in the northern hemisphere . During this northward migration of the sun as a result of the earth tilting along its axis , the sun crosses the
equator ( around March ) , moving over west Africa at this time on its journey to the northern hemisphere . West Africa comes directly under the sun at this
time . The sun is overhead throughout west Africa and over Nigeria during this period of the sun 's northward migration to the tropic of cancer in the northern
hemisphere . The whole of West Africa is heated intensely as result of the increased insolation received from the sun being overhead over west Africa .
Temperatures can climb as high as 35 ° C ( 95.0 ° F ) over west Africa during this time .
</item 3>

<item 4>
Geography of Nigeria
In the rainy season it is damp , and the rainfalls are usually abundant . The dry season of Nigeria is a period of little cloud cover in the southern part of
Nigeria to virtually no cloud cover in the northern part of Nigeria . The sun shines through the atmosphere with little obstructions from the clear skies making
the dry season in Nigeria a period of warm weather conditions.In the middle of the dry season around December , a dusty wind from the Sahara Desert called the
harmattan enters Nigeria from the northeastern part of the country blocking sun rays partially from shining and also creating haze in the atmosphere , this
activities of the wind lowers temperatures considerably saving inhabitants for sometime , from the scorching heat that would have occurred as a result of
clearer skies during the dry season . But with the withdrawal of this wind around March to April following the onset of the rainy season , temperatures can go
as high as 44 ° C ( 111.2 ° F ) in some parts of Nigeria . Semi temperate weather conditions prevail on the highlands in central Nigeria above 1,200 metres (
3,937 ft ) above sea level , namely the Jos Plateau .
</item 4>

<item 5>
Geography of Nigeria
North of this is fresh water swamp , containing different vegetation from the salt water mangrove swamps , and north of that is rain forest . The savannah zone
's three categories are divided into mm ' Guinean forest - savanna mosaic , made up of plains of tall grass which are interrupted by trees , the most common
across the country ; Sudan savannah , similar but with shorter grasses and shorter trees ; and Sahel savannah patches of grass and sand , found in the northeast
. Natural resources and land Use ( edit ) Nigeria 's natural resources include but are not limited to petroleum ( see petroleum in Nigeria ) , tin , columbite ,
iron ore , coal , limestone , lead , zinc , natural gas , hydropower , and arable land . Extreme points ( edit ) This is a list of the extreme points of Nigeria
, the points that are farther north , south , east or west than any other location . Northernmost point -- unnamed location on the border with Niger immediately
northwest of the town of Chadawa , Sokoto State . Easternmost point -- unnamed location on the border with Cameroon immediately east of the village of Munyego ,
Borno State .
</item 5>

<item 6>
Geography of Nigeria
Annual rainfall totals vary from 2400 to over 4000 millimeters . Niger Delta cities and their annually rainfall totals in millimeters : Warri -- 2,730 mm
Forcados ( coastal town in the Niger Delta ) -- 4,870 mm Port Harcourt -- 2,400 mm Calabar ( coastal city ) -- 3,070 mm ( rainiest city with over one million
people in Nigeria ) Bonny ( south of Port Harcourt ) -- 4,200 mm Vegetation ( edit ) Vegetation map of Nigeria . Nigeria is covered by three types of vegetation
: forests ( where there is significant tree cover ) , savannahs ( insignificant tree cover , with grasses and flowers located between trees ) , and montane land
. ( The latter is the least common , and is mainly found in the mountains near the Cameroon border . ) Both the forest zone and the savannah zone are divided
into three parts . Some of the forest zone 's most southerly portion , especially around the Niger River and Cross River deltas , is mangrove swamp ( see
Central African mangroves ) .
</item 6>

<item 7>
Geography of Nigeria
Southernmost point -- unnamed headland south of the town of Egeregere , Bayelsa State . Westernmost point -- unnamed location on the border with Benin Republic
immediately east of the Beninoise town of Jabata , Oyo State . References ( edit ) Jump up ^ http://www.britannica.com/EBchecked/topic/390302/monsoon Jump up ^
`` Archived copy '' . Archived from the original on 2011 - 05 - 11 . Retrieved 2011 - 05 - 27 . Jump up ^ http://iahs.info/redbooks/a281/iahs_281_277.pdf Jump
up ^ Adedoyin J.A. ( 1989 ) . `` Initiation of West African squall lines '' . Meteorology and Atmospheric Physics. 41 : 99 -- 103 . doi : 10.1007 / BF01043455 .
Jump up ^ `` Jos Plateau forest - grassland mosaic '' . Terrestrial Ecoregions . World Wildlife Fund .
</item 7>

<item 8>
Geography of Nigeria
The Tropical continental airmass ( CT ) loses its strength as a major airmass in the region of west Africa and over Nigeria at this time ( around February in
the southern part of Nigeria to June in northern Nigeria ) and begins to retreat coupled with the rising of air in form of convection within this airmass (
Tropical continental airmass ( CT ) ) , further weakening the dominance of the wind over west Africa and Nigeria . The Tropical continental airmass ( CT )
finally retreats from most part of Nigeria , and the West African atmosphere around April to May , leaving an empty atmosphere over Nigeria . The sun 's rays
enters into the atmosphere of Nigeria more intense than it does during the presence of the Tropical continental airmass , which contained dust ( in form of haze
) that reduced the intensity of the sun . The overheating of the west Africa land mass and Nigeria in particular creates a low pressure region over west Africa
and Nigeria . This low pressure zone attracts the Tropical Maritime Airmass ( MT ) from the south Atlantic Ocean since areas of low pressures experiences inward
blowing winds because winds are moving air blowing outwards from regions of high pressure to regions of low pressure .
</item 8>

<item 9>
Geography of Nigeria
Temperatures in the northern part of Nigeria can go as high as 48 ° C ( 118.4 ° F ) in cities like Maiduguri . The high temperatures coupled with an increase in
insolation causes a region of low pressure to develop over west Africa and Nigeria ( between March to May ) . The Tropical continental airmass ( CT ) from the
Sahara Desert in the northern part of West Africa , is weakened due to the overheating of the land surface in west Africa and Nigeria at this time . The
Tropical continental airmass ( CT ) begins to retreat northwards to the Sahara Desert due to massive heating of the land which transfers heat in the form of
convection into the Tropical continental airmass ( CT ) which constitutes the main layer of air above the land . This transfer of heat in the Tropical
continental airmass ( CT ) in turn , causes the wind to expand and become lighter as this is the normal behaviour for winds moving above intensely heated
grounds .
</item 9>

<item 10>
Geography of Nigeria
These are the dry season and the rainy season . The dry season is accompanied by a dust laden airmass from the Sahara Desert , locally known as Harmattan , or
by its main name , The Tropical Continental ( CT ) airmass , while the rainy season is heavily influenced by an airmass originating from the south atlantic
ocean , locally known as the south west wind , or by its main name , The Tropical Maritime ( MT ) airmass . These two major wind systems in Nigeria are known as
the trade winds . Trade winds ( edit ) Tropical Maritime airmass ( edit ) The tropical maritime airmass ( MT ) is responsible for Nigeria 's rainy season . This
wind ( the tropical maritime airmass ) invades the country from February in the southern part of Nigeria while it takes longer for the wind to fully cover the
whole of the country , reaching the northern part of Nigeria in June . Its invasion is as a result of the northward retreat , of the tropical continental
airmass ( CT ) known as the harmattan .
</item 10>

<item 11>
Geography of Nigeria
The Tropical monsoon climate has a very small temperature range . Then temperature ranges are almost constant throughout the year , for example , Warri town in
the southern part of Nigeria , records a maximum of 28 ° C ( 82.4 ° F ) for its hottest month while its lowest temperature is 26 ° C ( 78.8 ° F ) in its coldest
month . The temperature difference of Warri town is not more than 2 ° C ( 5 ° F ) . The southern part of Nigeria experiences heavy and abundant rainfall . These
storms are usually convectional in nature due to the regions proximity , to the equatorial belt . The annual rainfall received in this region is very high ,
usually above the 2,000 mm ( 78.7 in ) rainfall totals giving for tropical rainforest climates worldwide . Over 4,000 mm ( 157.5 in ) of rainfall is received in
the coastal region of Nigeria around the Niger delta area . Bonny town found in the coastal region of the Niger delta area in southern Nigeria receives well
over 4,000 mm ( 157.5 in ) of rainfall annually .
</item 11>

<item 12>
Geography of Nigeria
The Tropical Maritime Airmass is a warm humid and unstable trade wind due to its warmth . Convectional currents are easily set up within the airmass whenever
there is little instability in the airmass as a result of a slight to a very high orographic uplift in mountainous regions like the obudu plateau or the heating
of the land which can trigger the formation of cumulonimbus cloud leading to thunderstorms within the airmass . During the dominance of the Tropical Maritime
Airmass ( MT ) in the rainy season of Nigeria , mornings are bright and sunny , the sun 's heating of the land in the mornings and afternoons sets up
convectional currents , these currents rise vertically and cumulonimbus clouds are formed , by afternoons to evenings , torrential downpour follows . The
Easterly wave or the African easterly waves is another major contributor of rainfall during the summer monsoons months of May to September in Nigeria . The
nature of this waves changes at about the 15 degrees line . The waves that pass south of this line carry moisture and create convection that leads to rain
clouds .
</item 12>

<item 13>
Geography of Nigeria
Nigeria 's northern end is south of the 15 degrees line at about 14 degrees . Nigeria 's location in the wetter part of the easterly waves south of the 15
degree line creates wetter climatic conditions for Nigeria especially during the monsoons . Tropical continental airmass ( edit ) The Tropical Continental
Airmass ( CT ) locally known as the harmattan , is a wind originating from North Africa which crosses the Sahara Desert into west Africa to Nigeria . This
airmass dominates Nigeria 's climate during the dry season from December to March . The Tropical continental airmass is dusty and creates a haze within the
atmosphere of west Africa and Nigeria when it predominates . The haze is as a result of the dust within the airmass limiting visibility and blocking much of the
sun 's rays from reaching the earth . Effects of the tropical continental airmass ( edit ) The mass has no ability of forming rain due to low humidity within
the airmass , since it crosses the Sahara Desert , it picks up dust instead of water thereby creating little chances for rainfall .
</item 13>

<item 14>
Geography of Nigeria
00 ° N 8.00 ° E ﻿ / 10.00 ; 8.00 Retrieved from `` https://en.wikipedia.org/w/index.php?title=Geography_of_Nigeria&oldid=831059315 '' Categories : Geography of
Nigeria Hidden categories : Webarchive template wayback links Articles to be expanded from January 2011 All articles to be expanded Articles using small message
boxes Coordinates not on Wikidata Talk Contents About Wikipedia Languages Asturianu Български Español Français 한국어 Hausa Հայերեն Italiano עברית Polski Português
Русский Shqip Українська Vèneto Yorùbá 中文 9 more Edit links This page was last edited on 18 March 2018 , at 14 : 23 . Text is available under the Creative
Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a
registered trademark of the Wikimedia Foundation , Inc.
</item 14>

<item 15>
Geography of Nigeria
This climate , the tropical savanna climate exhibits a well marked rainy season and a dry season with a single peak known as the summer maximum due to its
distance from the equator . Temperatures are above 18 ° C ( 64 ° F ) throughout the year . Abuja , Nigeria 's capital city found in central Nigeria , has a
temperature range of 18.45 ° C ( 65.21 ° F ) to 36.9 ° C ( 98.4 ° F ) , and an annual rainfall of about 1,500 mm ( 59.1 in ) with a single rainfall maxima in
September . The single Dry season experienced in this climate , the tropical savanna climate in central Nigeria beginning from December to march , is hot and
dry with the Harmattan wind , a continental tropical ( CT ) airmass laden with dust from the Sahara Desert prevailing throughout this period .
</item 15>

<item 16>
Geography of Nigeria
Terrestrial Ecoregions . World Wildlife Fund . Jump up ^
http://sunday.dailytrust.com/index.php?option=com_content&view=article&id=3565:maiduguri-residents-how-we-cope-under-harsh-48-degree-celsius&catid=41:latest-news&Itemid=26
Archived 2011 - 08 - 30 at the Wayback Machine . Jump up ^ http://desertification.wordpress.com/2010/03/25/late-dust-storm-covers-nigeria-google-ap/ Jump up ^
College Park MD ( SPX ) ( Jun 11 , 2004 ) . `` EARTH OBSERVATION Researchers Seeing Double On African Monsoons '' . SPACE MEDIA NETWORK PROMOTIONS . Retrieved
27 May 2011 . Jump up ^ `` About the Country Nigeria '' . CANUK. 2011 . Archived from the original on 16 March 2011 . Retrieved 27 May 2011 . Jump up ^
http://www.nigeria-weather.com/ ^ Jump up to : `` Nigeria '' . Encarta . Microsoft .
</item 16>

<item 17>
Geography of Nigeria
Annual rainfall totals are lower compared to the southern and central part of Nigeria . The rainy season in the northern part of Nigeria last for only three to
four months ( June -- September ) . The rest of the year is hot and dry with temperatures climbing as high as 40 ° C ( 104.0 ° F ) . Alpine climate or highland
climate or mountain climate are found on highlands regions in Nigeria . Highlands with the alpine climate in Nigeria , are well over 1,520 metres ( 4,987 ft )
above sea level . Due to their location in the tropics , this elevation is high enough to reach the temperate climate line in the tropics thereby giving the
highlands , mountains and the plateau regions standing above this height , a cool mountain climate . Seasons ( edit ) Nigeria , like the rest of West Africa and
other tropical lands , has only two seasons . These are the dry season and the rainy season .
</item 17>

<item 18>
Geography of Nigeria
Temperatures on the Jos plateau ranges between 21 ° C to 25 ° C which are cool all year round . Temperate weather conditions occur on the highlands along the
Nigeria Cameroon border , in the eastern part of Nigeria . Highlands in these region attain an average height of more than 1,524 m ( 5,000 ft ) to some standing
above 2,000 metres ( 6,562 ft ) above sea level . The climate on these highlands is temperate all year round . The major highlands in this region are the Obudu
Plateau above 1,584 m ( 5,197 ft ) , Mambilla Plateau above 1,524 m ( 5,000 ft ) and Mt Chappal Waddi above 2,000 m ( 6,562 ft ) . Topography ( edit )
Topography of Nigeria Nigeria 's most expansive topographical region is that of the valleys of the Niger and Benue River valleys ( which merge into each other
and form a `` y '' shaped confluence at Lokoja ) . Plains rise to the north of the valleys .
</item 18>

<item 19>
Geography of Nigeria
The airmass makes life difficult as a result of low visibility which hampers transportation . The dust haze creates an almost desert conditions in the country
during the dominance of the Tropical continental airmass ( the harmattan ) . But its coming brings some relief to farmers since the low humidity present in the
air quickens the drying of their crops . Temperature ( edit ) Nigeria 's location in the tropics has given her a tropical hot climate . Temperatures in Nigeria
vary according to the seasons of the year as with other lands found in the tropics . Nigeria 's seasons are determined by rainfall with rainy season and dry
season being the major seasons in Nigeria . The rainy season of Nigeria brings in cooler weather to the country as a result of an increased cloud cover that
acts as a blockage to the intense sunshine of the tropics by blocking much of the suns rays in the rainy season ; this in turn cools the land , and the winds
above the ground remains cool thereby making for cooler temperatures during the rainy season . But afternoons in the rainy season can be hot and humid , a
feature of tropical climates .
</item 19>

<item 20>
Geography of Nigeria
The rest of the southeast receives between 2,000 and 3,000 mm ( 118.1 in ) of rain per year . The southern region of Nigeria experiences a double rainfall
maxima characterised by two high rainfall peaks , with a short dry season and a longer dry season falling between and after each peaks . The first rainy season
begins around March and last to the end of July with a peak in June , this rainy season is followed by a short dry break in August known as the August break
which is a short dry season lasting for two to three weeks in August . This break is broken by the short rainy season starting around early September and
lasting to Mid October with a peak period at the end of September . The ending of the short rainy season in October is followed by long dry season . This period
starts from late October and lasts till early March with peak dry conditions between early December and late February . The tropical savanna climate or tropical
wet and dry climate , is extensive in area and covers most of Western Nigeria to central Nigeria beginning from the Tropical rainforest climate boundary in
southern Nigeria to the central part of Nigeria , where it exerts enormous influence on the region .
</item 20>
=== END ITEM id=f76842a715aa7e37 ===
