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

=== ITEM id=a9e4d6b6dc224894 ===
Gold sentences and facts:
Sentence 0: A board of directors is a recognized group of people who jointly oversee the activities of an organization , which can be either a for - profit business , nonprofit organization , or a government agency . Such a board 's powers , duties , and responsibilities are determined by government regulations ( including the jurisdiction 's corporations law ) and the organization 's own constitution and bylaws . These authorities may specify the number of members of the board , how they are to be chosen , and how often they are to meet .
  Fact 0.0: A board of directors is a recognized group of people.
  Fact 0.1: A board of directors jointly oversees the activities of an organization.
  Fact 0.2: An organization overseen by a board of directors can be a for-profit business, a nonprofit organization, or a government agency.
  Fact 0.3: A board's powers, duties, and responsibilities are determined by government regulations, including the jurisdiction's corporations law.
  Fact 0.4: A board's powers, duties, and responsibilities are determined by the organization's own constitution and bylaws.
  Fact 0.5: The authorities over a board may specify the number of members of the board.
  Fact 0.6: The authorities over a board may specify how board members are chosen.
  Fact 0.7: The authorities over a board may specify how often the board is to meet.

Retrieved items:
<item 1>
Board of directors
^ Jump up to : Robert 2011 , p. 481 - 483 . Jump up ^ McNamara , Carter . `` Overview of Roles and Responsibilities of Corporate Board of Directors '' . Free
Management Library . Authenticity Consulting , LLC . Retrieved 2008 - 01 - 26 . Jump up ^ `` Basic Role of the Board '' . Governance Basics . Institute on
Governance ( Canada ) . Archived from the original on 30 December 2007 . Retrieved 2008 - 01 - 27 . ^ Jump up to : Robert 2011 , p. 484 . Jump up ^ This section
was developed from numerous definitions in USLegal.com , BusinessDictionary.com , Dictionary.com , The Free Dictionary by Farlex ( `` inside director '' ; ``
executive director '' ; `` outside director '' ; `` nonexecutive director '' ) , Macmillan Dictionary , and Economics-dictionary.com . Jump up ^ `` Executive
Director '' . Investopedia . Retrieved 24 May 2013 . Jump up ^ `` Outside Director '' . Investopedia . Retrieved 24 May 2013 .
</item 1>

<item 2>
Board of directors
The setup of a board of directors vary widely across organizations and may include provisions that are applicable to corporations , in which the `` shareholders
'' are the members of the organization . A difference may be that the membership elects the officers of the organization , such as the president and the
secretary , and the officers become members of the board in addition to the directors and retain those duties on the board . The directors may also be
classified as officers in this situation . There may also be ex-officio members of the board , or persons who are members due to another position that they hold
. These ex-officio members have all the same rights as the other board members . Members of the board may be removed before their term is complete . Details on
how they can be removed are usually provided in the bylaws . If the bylaws do not contain such details , the section on disciplinary procedures in Robert 's
Rules of Order may be used . Corporations ( edit ) In a publicly held company , directors are elected to represent and are legally obligated as fiduciaries to
represent owners of the company -- the shareholders / stockholders .
</item 2>

<item 3>
Board of directors
However , in membership organizations , the members elect the president of the organization and the president becomes the chair of the board , unless the bylaws
say otherwise . Directors ( edit ) The directors of an organization are the persons who are members of its board . Several specific terms categorize directors
by the presence or absence of their other relationships to the organization . Inside director ( edit ) An inside director is a director who is also an employee
, officer , chief executive , major shareholder , or someone similarly connected to the organization . Inside directors represent the interests of the entity 's
stakeholders , and often have special knowledge of its inner workings , its financial or market position , and so on .
</item 3>

<item 4>
Board of directors
Process and structure ( edit ) The process for running a board , sometimes called the board process , includes the selection of board members , the setting of
clear board objectives , the dissemination of documents or board package to the board members , the collaborative creation of an agenda for the meeting , the
creation and follow - up of assigned action items , and the assessment of the board process through standardized assessments of board members , owners , and
CEOs . The science of this process has been slow to develop due to the secretive nature of the way most companies run their boards , however some
standardization is beginning to develop . Some who are pushing for this standardization in the USA are the National Association of Corporate Directors ,
McKinsey Consulting and The Board Group . Board meetings ( edit ) A board of directors conducts its meetings according to the rules and procedures contained in
its governing documents . These procedures may allow the board to conduct its business by conference call or other electronic means . They may also specify how
a quorum is to be determined . Most organizations have adopted Robert 's Rules of Order as its guide to supplement its own rules .
</item 4>

<item 5>
Board of directors
Most organizations have adopted Robert 's Rules of Order as its guide to supplement its own rules . In this book , the rules for conducting board meetings may
be less formal if there is no more than about a dozen board members present . An example of the informality is that motions are not required if it 's clear what
is being discussed . Size ( edit ) Historically , nonprofit boards have not uncommonly had large boards with up to twenty - four members , but a modern trend is
to have smaller boards as small as six or seven people . Studies suggest that after seven people , each additional person reduces the effectiveness of group -
decision - making . Non-corporate boards ( edit ) The role and responsibilities of a board of directors vary depending on the nature and type of business entity
and the laws applying to the entity ( see types of business entity ) . For example , the nature of the business entity may be one that is traded on a public
market ( public company ) , not traded on a public market ( a private , limited or closely held company ) , owned by family members ( a family business ) , or
exempt from income taxes ( a non-profit , not for profit , or tax - exempt entity ) .
</item 5>

<item 6>
Board of directors
According to Investopedia , some analysts think the ideal size is seven . State law may specify a minimum number of directors , maximum number of directors ,
and qualifications for directors ( e.g. whether board members must be individuals or may be business entities ) . Committees ( edit ) While a board may have
several committees , two -- the compensation committee and audit committee -- are critical and must be made up of at least three independent directors and no
inside directors . Other common committees in boards are nominating and governance . Compensation ( edit ) Directors of Fortune 500 companies received median
pay of $234,000 in 2011 . Directorship is a part - time job . A recent National Association of Corporate Directors study found directors averaging just 4.3
hours a week on board work . Surveys indicate that about 20 % of nonprofit foundations pay their board members , and 2 % of American nonprofit organizations do
. 80 % of nonprofit organizations require board members to personally contribute to the organization , as BoardSource recommends . This percentage has increased
in recent years .
</item 6>

<item 7>
Board of directors
3 `` Conflict of duty and interest '' 6.6. 3.1 Transactions with the company 6.6. 3.2 Use of corporate property , opportunity , or information 6.6. 3.3
Competing with the company 6.6. 4 Common law duties of care and skill 6.6. 5 Remedies for breach of duty 6.6. 6 Current trends 6.7 United States 6.7. 1 Sarbanes
-- Oxley Act 6.7. 2 Size 6.7. 3 Committees 6.7. 4 Compensation 6.8 Criticism 7 See also 8 Notes 9 References 9.1 Citations 9.2 Sources 10 External links
Terminology ( edit ) Other names include board of directors and advisors , board of governors , board of managers , board of regents , board of trustees , or
board of visitors . It may also be called `` the executive board '' and is often simply referred to as `` the board '' . Roles ( edit ) Business administration
Management of a business Accounting ( show ) Management accounting Financial accounting Financial audit Business entities ( show ) Cooperative Corporation
</item 7>

<item 8>
Board of directors
Some jurisdictions also permit the board of directors to appoint directors , either to fill a vacancy which arises on resignation or death , or as an addition
to the existing directors. ( needs citation ) In practice , it can be quite difficult to remove a director by a resolution in general meeting . In many legal
systems , the director has a right to receive special notice of any resolution to remove him or her ; the company must often supply a copy of the proposal to
the director , who is usually entitled to be heard by the meeting . The director may require the company to circulate any representations that he wishes to make
. Furthermore , the director 's contract of service will usually entitle him to compensation if he is removed , and may often include a generous `` golden
parachute '' which also acts as a deterrent to removal . A recent study examines how corporate shareholders voted in director elections in the United States .
It found that directors received fewer votes from shareholders when their companies performed poorly , had excess CEO compensation , or had poor shareholder
protection . Also , directors received fewer votes when they did not regularly attend board meetings or received negative recommendations from a proxy advisory
firm .
</item 8>

<item 9>
Board of directors
There are numerous types of business entities available throughout the world such as a corporation , limited liability company , cooperative , business trust ,
partnership , private limited company , and public limited company . Much of what has been written about boards of directors relates to boards of directors of
business entities actively traded on public markets . More recently , however , material is becoming available for boards of private and closely held businesses
including family businesses . A board - only organization is one whose board is self - appointed , rather than being accountable to a base of members through
elections ; or in which the powers of the membership are extremely limited . Membership organizations ( edit ) In membership organizations , such as a society
made up of members of a certain profession or one advocating a certain cause , a board of directors may have the responsibility of running the organization in
between meetings of the membership , especially if the membership meets infrequently , such as only at an annual general meeting . The amount of powers and
authority delegated to the board depend on the bylaws and rules of the particular organization . Some organizations place matters exclusively in the board 's
control while in others , the general membership retains full power and the board can only make recommendations .
</item 9>

<item 10>
Board of directors
Inside director -- a director who , in addition to serving on the board , has a meaningful connection to the organization Outside director -- a director who ,
other than serving on the board , has no meaningful connections to the organization Executive director -- an inside director who is also an executive with the
organization . The term is also used , in a completely different sense , to refer to a CEO Non-executive director -- an inside director who is not an executive
with the organization Shadow or de facto director -- an individual who is not a named director but who nevertheless directs or controls the organization Nominee
director -- an individual who is appointed by a shareholder , creditor or interest group ( whether contractually or by resolution at a company meeting ) and who
has a continuing loyalty to the appointor / s or other interest in the appointing company Individual directors often serve on more than one board . This
practice results in an interlocking directorate , where a relatively small number of individuals have significant influence over a large number of important
entities . This situation can have important corporate , social , economic , and legal consequences , and has been the subject of significant research .
</item 10>

<item 11>
Board of directors
crisis Sales Security Service Strategic Supply chain Systems administrator Talent Technology Organization ( show ) Architecture Behavior Communication Culture
Conflict Development Engineering Hierarchy Patterns Space Structure Trade ( show ) Business analysis Business ethics Business plan Business judgment rule
Consumer behaviour Business operations International business Business model International trade Business process Business statistics Business and economics
portal Typical duties of boards of directors include : governing the organization by establishing broad policies and setting out strategic objectives ;
selecting , appointing , supporting and reviewing the performance of the chief executive ( of which the titles vary from organization to organization ; the
chief executive may be titled chief executive officer , president or executive director ) ; terminating the chief executive ; ensuring the availability of
adequate financial resources ; approving annual budgets ; accounting to the stakeholders for the organization 's performance ; setting the salaries ,
compensation and benefits of senior management ; The legal responsibilities of boards and board members vary with the nature of the organization , and between
jurisdictions . For companies with publicly trading stock , these responsibilities are typically much more rigorous and complex than for those of other types .
Typically , the board chooses one of its members to be the chairman ( more usually now called the `` chair '' or `` chairperson '' ) , who holds whatever title
is specified in the bylaws or articles of association .
</item 11>

<item 12>
Board of directors
Typical inside directors are : A chief executive officer ( CEO ) who may also be chairman of the board Other executives of the organization , such as its chief
financial officer ( CFO ) or executive vice president Large shareholders ( who may or may not also be employees or officers ) Representatives of other
stakeholders such as labor unions , major lenders , or members of the community in which the organization is located An inside director who is employed as a
manager or executive of the organization is sometimes referred to as an executive director ( not to be confused with the title executive director sometimes used
for the CEO position in some organizations ) . Executive directors often have a specified area of responsibility in the organization , such as finance ,
marketing , human resources , or production . Outside director ( edit ) Main article : Independent director An outside director is a member of the board who is
not otherwise employed by or engaged with the organization , and does not represent any of its stakeholders . A typical example is a director who is president
of a firm in a different industry . Outside directors are not employees of the company or affiliated with it in any other way . Outside directors bring outside
experience and perspectives to the board .
</item 12>

<item 13>
Board of directors
In most common law countries , the powers of the board are vested in the board as a whole , and not in the individual directors . However , in instances an
individual director may still bind the company by his acts by virtue of his ostensible authority ( see also : the rule in Turquand 's Case ) . Duties ( edit )
Main articles : Directors ' duties and Fiduciary duties Because directors exercise control and management over the organization , but organizations are ( in
theory ) run for the benefit of the shareholders , the law imposes strict duties on directors in relation to the exercise of their duties . The duties imposed
on directors are fiduciary duties , similar to those that the law imposes on those in similar positions of trust : agents and trustees . The duties apply to
each director separately , while the powers apply to the board jointly . Also , the duties are owed to the company itself , and not to any other entity . This
does not mean that directors can never stand in a fiduciary relationship to the individual shareholders ; they may well have such a duty in certain
circumstances . `` Proper purpose '' ( edit ) Directors must exercise their powers for a proper purpose .
</item 13>

<item 14>
Board of directors
This ensures a distinction between management by the executive board and governance by the supervisory board and allows for clear lines of authority . The aim
is to prevent a conflict of interest and too much power being concentrated in the hands of one person . There is a strong parallel here with the structure of
government , which tends to separate the political cabinet from the management civil service . In the United States , the board of directors ( elected by the
shareholders ) is often equivalent to the supervisory board , while the executive board may often be known as the executive committee ( operating committee or
executive council ) , composed of the CEO and their direct reports ( other C - level officers , division / subsidiary heads ) . History ( edit ) The meeting
room of the Heren XVII ( nl ) , the Dutch East India Company 's board of directors , in the Oost - Indisch Huis ( Amsterdam ) . The Dutch East India Company (
VOC ) is often considered by many to be an early pioneering model of the modern corporation . In 1610 , the company established its administrative center ( the
VOC 's second headquarters ) in Batavia with a Governor - General in charge , as the company 's de facto chief executive .
</item 14>

<item 15>
Board of directors
In this capacity they establish policies and make decisions on issues such as whether there is dividend and how much it is , stock options distributed to
employees , and the hiring / firing and compensation of upper management . Governance ( edit ) Theoretically , the control of a company is divided between two
bodies : the board of directors , and the shareholders in general meeting . In practice , the amount of power exercised by the board varies with the type of
company . In small private companies , the directors and the shareholders are normally the same people , and thus there is no real division of power . In large
public companies , the board tends to exercise more of a supervisory role , and individual responsibility and management tends to be delegated downward to
individual professional executives ( such as a finance director or a marketing director ) who deal with particular areas of the company 's affairs . Another
feature of boards of directors in large public companies is that the board tends to have more de facto power . Many shareholders grant proxies to the directors
to vote their shares at general meetings and accept all recommendations of the board rather than try to get involved in management , since each shareholder 's
power , as well as interest and information is so small .
</item 15>

<item 16>
Board of directors
The changes have therefore been the subject of some criticism . United States ( edit ) Sarbanes -- Oxley Act ( edit ) The Sarbanes -- Oxley Act of 2002 has
introduced new standards of accountability on boards of U.S. companies or companies listed on U.S. stock exchanges . Under the Act , directors risk large fines
and prison sentences in the case of accounting crimes . Internal control is now the direct responsibility of directors . The vast majority of companies covered
by the Act have hired internal auditors to ensure that the company adheres to required standards of internal control . The internal auditors are required by law
to report directly to an audit board , consisting of directors more than half of whom are outside directors , one of whom is a `` financial expert . '' The law
requires companies listed on the major stock exchanges ( NYSE , NASDAQ ) to have a majority of independent directors -- directors who are not otherwise employed
by the firm or in a business relationship with it . Size ( edit ) According to the Corporate Library 's study , the average size of publicly traded company 's
board is 9.2 members , and most boards range from 3 to 31 members .
</item 16>

<item 17>
Board of directors
The board of directors appoints the chief executive officer of the corporation and sets out the overall strategic direction . In corporations with dispersed
ownership , the identification and nomination of directors ( that shareholders vote for or against ) are often done by the board itself , leading to a high
degree of self - perpetuation . In a non-stock corporation with no general voting membership , the board is the supreme governing body of the institution ; its
members are sometimes chosen by the board itself . Contents ( hide ) 1 Terminology 2 Roles 3 Directors 3.1 Inside director 3.2 Outside director 3.3 Terminology
4 Process and structure 4.1 Board meetings 4.2 Size 5 Non-corporate boards 5.1 Membership organizations 6 Corporations 6.1 Governance 6.2 Two - tier system 6.3
History 6.4 Election and removal 6.5 Exercise of powers 6.6 Duties 6.6. 1 `` Proper purpose '' 6.6. 2 `` Unfettered discretion '' 6.6. 3 `` Conflict of duty and
interest '' 6.6.
</item 17>

<item 18>
Board of directors
See also ( edit ) Alternate director Celebrity board director Chairman Chief executive officer Corporate governance Corporate title Gender representation on
corporate boards of directors Interlocking directorate Governing boards of colleges and universities in the United States Managing director Non-executive
director Parliamentary procedure in the corporate world President ( corporate title ) Supervisory board ( in German : `` Aufsichtsrat '' ) Trustee Vorstand ,
German for `` management board '' Notes ( edit ) Jump up ^ For example , in the United Kingdom , see section 303 of the Companies Act 1985 . Jump up ^ In the
United Kingdom it is 28 days ' notice , see sections 303 ( 2 ) and 379 of the Companies Act 1985 . Jump up ^ In the United Kingdom , see section 304 ( 1 ) of
the Companies Act 1985 . A private company can not use a written resolution under section 381A -- a meeting must be held . Jump up ^ In the United Kingdom , see
sections 303 ( 2 ) and ( 3 ) of the Companies Act 1985 .
</item 18>

<item 19>
Board of directors
Although in 2002 the New York Stock Exchange and the NASDAQ required that nominating committees consist of independent directors as a condition of listing ,
nomination committees have historically received input from management in their selections even when the CEO does not have a position on the board . Shareholder
nominations can only occur at the general meeting itself or through the prohibitively expensive process of mailing out ballots separately ; in May 2009 the SEC
proposed a new rule allowing shareholders meeting certain criteria to add nominees to the proxy statement . In practice for publicly traded companies , the
managers ( inside directors ) who are purportedly accountable to the board of directors have historically played a major role in selecting and nominating the
directors who are voted on by the shareholders , in which case more `` gray outsider directors '' ( independent directors with conflicts of interest ) are
nominated and elected . Directors may also leave office by resignation or death . In some legal systems , directors may also be removed by a resolution of the
remaining directors ( in some countries they may only do so `` with cause '' ; in others the power is unrestricted ) .
</item 19>

<item 20>
Board of directors
Board of directors - wikipedia Board of directors Jump to : navigation , search `` Board Room '' and `` Board of Trustees '' redirect here . For other uses ,
see Board Room ( disambiguation ) and Board of Trustees ( disambiguation ) . A meeting of a board of directors of the Leipzig -- Dresden Railway Company in 1852
A board of directors is a recognized group of people who jointly oversee the activities of an organization , which can be either a for - profit business ,
nonprofit organization , or a government agency . Such a board 's powers , duties , and responsibilities are determined by government regulations ( including
the jurisdiction 's corporations law ) and the organization 's own constitution and bylaws . These authorities may specify the number of members of the board ,
how they are to be chosen , and how often they are to meet . In an organization with voting members , the board is accountable to , and might be subordinate to
, the organization 's full membership , which usually vote for the members of the board . In a stock corporation , non-executive directors are voted for by the
shareholders and the board is the highest authority in the management of the corporation .
</item 20>
=== END ITEM id=a9e4d6b6dc224894 ===

=== ITEM id=2d86bcaa9f2a5255 ===
Gold sentences and facts:
Sentence 0: No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers ( millions ) 70 `` The Flash Reborn '' Glen Winter Story by : Andrew Kreisberg Teleplay by : Todd Helbing & Eric Wallace October 10 , 2017 ( 2017 - 10 - 10 ) T27. 13401 2.84 71 `` Mixed Signals '' Alexandra La Roche Jonathan Butler & Gabriel Garza October 17 , 2017 ( 2017 - 10 - 17 ) T27. 13402 2.54 72 `` Luck Be a Lady '' Armen V. Kevorkian Sam Chalsen & Judalina Neira October 24 , 2017 ( 2017 - 10 - 24 ) T27. 13403 2.62 73 `` Elongated Journey Into Night '' Tom Cavanagh Sterling Gates & Thomas Pound October 31 , 2017 ( 2017 - 10 - 31 ) T27. 13404 1.99 74 5 `` Girls Night Out '' Laura Belsey Lauren Certo & Kristen Kim November 7 , 2017 ( 2017 - 11 - 07 ) T27. 13405 2.38 75 6 `` When Harry Met Harry ... '' Brent Crowell Jonathan Butler & Gabriel Garza November 14 , 2017 ( 2017 - 11 - 14 ) T27. 13406 2.46 76 7 `` Therefore I Am '' David McWhirter Eric Wallace & Thomas Pound November 21 , 2017 ( 2017 - 11 - 21 ) T27. 13407 2.20 77 8 `` Crisis on Earth - X , Part 3 '' Dermott Downs Story by : Andrew Kreisberg & Marc Guggenheim Teleplay by : Todd Helbing November 28 , 2017 ( 2017 - 11 - 28 ) T27. 13408 2.82 78 9 `` Do n't Run '' Stefan Pleszczynski Sam Chalsen & Judalina Neira December 5 , 2017 ( 2017 - 12 - 05 ) T27. 13409 2.22 79 10 `` The Trial of The Flash '' Philip Chipera Lauren Certo & Kristen Kim January 16 , 2018 ( 2018 - 01 - 16 ) T27. 13410 2.51 80 11 `` The Elongated Knight Rises '' Alexandra La Roche Sterling Gates & Thomas Pound January 23 , 2018 ( 2018 - 01 - 23 ) T27. 13411 2.12 81 12 `` Honey , I Shrunk Team Flash '' Chris Peppe Sam Chalsen & Judalina Neira January 30 , 2018 ( 2018 - 01 - 30 ) T27. 13412 2.60 82 13 `` True Colors '' Tara Nicole Weyr Jonathan Butler & Gabriel Garza February 6 , 2018 ( 2018 - 02 - 06 ) T27. 13413 2.28 83 14 `` Subject 9 '' Ralph Hemecker Mike Alber & Gabe Snyder February 27 , 2018 ( 2018 - 02 - 27 ) T27. 13414 2.12 84 15 `` Enter Flashtime '' Gregory Smith Todd Helbing & Sterling Gates March 6 , 2018 ( 2018 - 03 - 06 ) T27. 13415 2.04 85 16 `` Run , Iris , Run '' Harry Jierjian Eric Wallace March 13 , 2018 ( 2018 - 03 - 13 ) T27. 13416 2.09 86 17 `` Null and Annoyed '' Kevin Smith Lauren Certo & Kristen Kim April 10 , 2018 ( 2018 - 04 - 10 ) T27. 13417 1.82 87 18 `` Lose Yourself '' Hanelle Culpepper Jonathan Butler & Gabriel Garza April 17 , 2018 ( 2018 - 04 - 17 ) T27. 13418 1.88 88 19 `` Fury Rogue '' Rachel Talalay Joshua V. Gilbert & Jeff Hersh April 24 , 2018 ( 2018 - 04 - 24 ) TBA 1.90 89 20 `` Therefore She Is '' Rob J. Greenlea Sterling Gates & Thomas Pound May 1 , 2018 ( 2018 - 05 - 01 ) TBA TBD 90 21 `` Harry and the Harrisons '' Kevin Mock Judalina Neira & Lauren Certo May 8 , 2018 ( 2018 - 05 - 08 ) TBA TBD 91 22 `` Think Fast '' Viet Nguyen Sam Chalsen & Kristen Kim May 15 , 2018 ( 2018 - 05 - 15 ) TBA TBD 92 23 `` We Are the Flash '' TBA TBA May 22 , 2018 ( 2018 - 05 - 22 ) TBA TBD
  Fact 0.0: Episode 70 overall is titled The Flash Reborn.
  Fact 0.1: The Flash Reborn was directed by Glen Winter.
  Fact 0.2: The Flash Reborn had story by Andrew Kreisberg and teleplay by Todd Helbing and Eric Wallace.
  Fact 0.3: The Flash Reborn aired October 10, 2017, with production code T27.13401 and 2.84 million U.S. viewers.
  Fact 0.4: Episode 71 overall is titled Mixed Signals.
  Fact 0.5: Mixed Signals was directed by Alexandra La Roche.
  Fact 0.6: Mixed Signals was written by Jonathan Butler and Gabriel Garza.
  Fact 0.7: Mixed Signals aired October 17, 2017, with production code T27.13402 and 2.54 million U.S. viewers.
  Fact 0.8: Episode 72 overall is titled Luck Be a Lady.
  Fact 0.9: Luck Be a Lady was directed by Armen V. Kevorkian.
  Fact 0.10: Luck Be a Lady was written by Sam Chalsen and Judalina Neira.
  Fact 0.11: Luck Be a Lady aired October 24, 2017, with production code T27.13403 and 2.62 million U.S. viewers.
  Fact 0.12: Episode 73 overall is titled Elongated Journey Into Night.
  Fact 0.13: Elongated Journey Into Night was directed by Tom Cavanagh.
  Fact 0.14: Elongated Journey Into Night was written by Sterling Gates and Thomas Pound.
  Fact 0.15: Elongated Journey Into Night aired October 31, 2017, with production code T27.13404 and 1.99 million U.S. viewers.
  Fact 0.16: Episode 74 overall is episode 5 of its season and is titled Girls Night Out.
  Fact 0.17: Girls Night Out was directed by Laura Belsey.
  Fact 0.18: Girls Night Out was written by Lauren Certo and Kristen Kim.
  Fact 0.19: Girls Night Out aired November 7, 2017, with production code T27.13405 and 2.38 million U.S. viewers.
  Fact 0.20: Episode 75 overall is episode 6 of its season and is titled When Harry Met Harry ...
  Fact 0.21: When Harry Met Harry ... was directed by Brent Crowell.
  Fact 0.22: When Harry Met Harry ... was written by Jonathan Butler and Gabriel Garza.
  Fact 0.23: When Harry Met Harry ... aired November 14, 2017, with production code T27.13406 and 2.46 million U.S. viewers.
  Fact 0.24: Episode 76 overall is episode 7 of its season and is titled Therefore I Am.
  Fact 0.25: Therefore I Am was directed by David McWhirter.
  Fact 0.26: Therefore I Am was written by Eric Wallace and Thomas Pound.
  Fact 0.27: Therefore I Am aired November 21, 2017, with production code T27.13407 and 2.20 million U.S. viewers.
  Fact 0.28: Episode 77 overall is episode 8 of its season and is titled Crisis on Earth - X, Part 3.
  Fact 0.29: Crisis on Earth - X, Part 3 was directed by Dermott Downs.
  Fact 0.30: Crisis on Earth - X, Part 3 had story by Andrew Kreisberg and Marc Guggenheim and teleplay by Todd Helbing.
  Fact 0.31: Crisis on Earth - X, Part 3 aired November 28, 2017, with production code T27.13408 and 2.82 million U.S. viewers.
  Fact 0.32: Episode 78 overall is episode 9 of its season and is titled Don't Run.
  Fact 0.33: Don't Run was directed by Stefan Pleszczynski.
  Fact 0.34: Don't Run was written by Sam Chalsen and Judalina Neira.
  Fact 0.35: Don't Run aired December 5, 2017, with production code T27.13409 and 2.22 million U.S. viewers.
  Fact 0.36: Episode 79 overall is episode 10 of its season and is titled The Trial of The Flash.
  Fact 0.37: The Trial of The Flash was directed by Philip Chipera.
  Fact 0.38: The Trial of The Flash was written by Lauren Certo and Kristen Kim.
  Fact 0.39: The Trial of The Flash aired January 16, 2018, with production code T27.13410 and 2.51 million U.S. viewers.
  Fact 0.40: Episode 80 overall is episode 11 of its season and is titled The Elongated Knight Rises.
  Fact 0.41: The Elongated Knight Rises was directed by Alexandra La Roche.
  Fact 0.42: The Elongated Knight Rises was written by Sterling Gates and Thomas Pound.
  Fact 0.43: The Elongated Knight Rises aired January 23, 2018, with production code T27.13411 and 2.12 million U.S. viewers.
  Fact 0.44: Episode 81 overall is episode 12 of its season and is titled Honey, I Shrunk Team Flash.
  Fact 0.45: Honey, I Shrunk Team Flash was directed by Chris Peppe.
  Fact 0.46: Honey, I Shrunk Team Flash was written by Sam Chalsen and Judalina Neira.
  Fact 0.47: Honey, I Shrunk Team Flash aired January 30, 2018, with production code T27.13412 and 2.60 million U.S. viewers.
  Fact 0.48: Episode 82 overall is episode 13 of its season and is titled True Colors.
  Fact 0.49: True Colors was directed by Tara Nicole Weyr.
  Fact 0.50: True Colors was written by Jonathan Butler and Gabriel Garza.
  Fact 0.51: True Colors aired February 6, 2018, with production code T27.13413 and 2.28 million U.S. viewers.
  Fact 0.52: Episode 83 overall is episode 14 of its season and is titled Subject 9.
  Fact 0.53: Subject 9 was directed by Ralph Hemecker.
  Fact 0.54: Subject 9 was written by Mike Alber and Gabe Snyder.
  Fact 0.55: Subject 9 aired February 27, 2018, with production code T27.13414 and 2.12 million U.S. viewers.
  Fact 0.56: Episode 84 overall is episode 15 of its season and is titled Enter Flashtime.
  Fact 0.57: Enter Flashtime was directed by Gregory Smith.
  Fact 0.58: Enter Flashtime was written by Todd Helbing and Sterling Gates.
  Fact 0.59: Enter Flashtime aired March 6, 2018, with production code T27.13415 and 2.04 million U.S. viewers.
  Fact 0.60: Episode 85 overall is episode 16 of its season and is titled Run, Iris, Run.
  Fact 0.61: Run, Iris, Run was directed by Harry Jierjian.
  Fact 0.62: Run, Iris, Run was written by Eric Wallace.
  Fact 0.63: Run, Iris, Run aired March 13, 2018, with production code T27.13416 and 2.09 million U.S. viewers.
  Fact 0.64: Episode 86 overall is episode 17 of its season and is titled Null and Annoyed.
  Fact 0.65: Null and Annoyed was directed by Kevin Smith.
  Fact 0.66: Null and Annoyed was written by Lauren Certo and Kristen Kim.
  Fact 0.67: Null and Annoyed aired April 10, 2018, with production code T27.13417 and 1.82 million U.S. viewers.
  Fact 0.68: Episode 87 overall is episode 18 of its season and is titled Lose Yourself.
  Fact 0.69: Lose Yourself was directed by Hanelle Culpepper.
  Fact 0.70: Lose Yourself was written by Jonathan Butler and Gabriel Garza.
  Fact 0.71: Lose Yourself aired April 17, 2018, with production code T27.13418 and 1.88 million U.S. viewers.
  Fact 0.72: Episode 88 overall is episode 19 of its season and is titled Fury Rogue.
  Fact 0.73: Fury Rogue was directed by Rachel Talalay.
  Fact 0.74: Fury Rogue was written by Joshua V. Gilbert and Jeff Hersh.
  Fact 0.75: Fury Rogue aired April 24, 2018, with production code TBA and 1.90 million U.S. viewers.
  Fact 0.76: Episode 89 overall is episode 20 of its season and is titled Therefore She Is.
  Fact 0.77: Therefore She Is was directed by Rob J. Greenlea.
  Fact 0.78: Therefore She Is was written by Sterling Gates and Thomas Pound.
  Fact 0.79: Therefore She Is aired May 1, 2018, with production code TBA and viewer count TBD.
  Fact 0.80: Episode 90 overall is episode 21 of its season and is titled Harry and the Harrisons.
  Fact 0.81: Harry and the Harrisons was directed by Kevin Mock.
  Fact 0.82: Harry and the Harrisons was written by Judalina Neira and Lauren Certo.
  Fact 0.83: Harry and the Harrisons aired May 8, 2018, with production code TBA and viewer count TBD.
  Fact 0.84: Episode 91 overall is episode 22 of its season and is titled Think Fast.
  Fact 0.85: Think Fast was directed by Viet Nguyen.
  Fact 0.86: Think Fast was written by Sam Chalsen and Kristen Kim.
  Fact 0.87: Think Fast aired May 15, 2018, with production code TBA and viewer count TBD.
  Fact 0.88: Episode 92 overall is episode 23 of its season and is titled We Are the Flash.
  Fact 0.89: The director and writers of We Are the Flash are listed as TBA.
  Fact 0.90: We Are the Flash aired May 22, 2018, with production code TBA and viewer count TBD.

Retrieved items:
<item 1>
List of The Flash episodes
She then shows the team the completed speed force trap , which requires a high amount of energy . The final scene cuts to a room that has an alien power source
, as well as King Shark . 68 22 `` Infantino Street '' Michael Allowitz Story by : Andrew Kreisberg Teleplay by : Grainne Godfree May 16 , 2017 ( 2017 - 05 - 16
) T27. 13122 2.48 With 24 hours left before Iris dies , Team Flash learns that there is only one energy source that can power the `` Speed Force Bazooka '' in
the form of a salvaged Dominator technology held at an A.R.G.U.S. facility . Barry and Cisco ask Lyla for it , but she refuses because of her mistrust of Barry
due to his creation of Flashpoint . Barry then visits Snart in 1892 , when he was travelling with the Legends , and recruits him to help Barry break into
A.R.G.U.S. and steal the device . In the process , A.R.G.U.S.
</item 1>

<item 2>
List of The Flash episodes
9 4.68 15 `` The Wrath of Savitar '' March 7 , 2017 0.9 / 3 2.52 0.7 1.71 1.6 4.23 16 `` Into the Speed Force '' March 14 , 2017 0.9 / 3 2.39 0.7 1.70 1.6 4.10
17 `` Duet '' March 21 , 2017 1.0 / 4 2.71 0.8 1.88 1.8 4.59 18 `` Abra Kadabra '' March 28 , 2017 0.9 / 3 2.39 0.7 1.67 1.6 4.06 19 `` The Once and Future
Flash '' April 25 , 2017 1.0 / 4 2.67 0.9 1.90 1.9 4.57 20 `` I Know Who You Are '' May 2 , 2017 1.0 / 4 2.69 0.8 1.
</item 2>

<item 3>
List of The Flash episodes
25 23 October 4 , 2016 ( 2016 - 10 - 04 ) May 23 , 2017 ( 2017 - 05 - 23 ) 120 3.50 23 October 10 , 2017 ( 2017 - 10 - 10 ) May 22 , 2018 ( 2018 - 05 - 22 ) TBA
TBA Episodes ( edit ) Season 1 ( 2014 -- 15 ) ( edit ) No . overall No. in season Title Directed by Written by Original air date Prod . code U.S. viewers (
millions ) `` Pilot '' David Nutter Story by : Greg Berlanti & Andrew Kreisberg & Geoff Johns Teleplay by : Andrew Kreisberg & Geoff Johns October 7 , 2014 (
2014 - 10 - 07 ) 296648 4.83 Barry Allen , a forensic crime scene assistant for Central City Police Department , is struck by lightning during a storm that is
created after a particle accelerator from S.T.A.R. Labs explodes . In a coma for nine months , Barry awakens in S.T.A.R.
</item 3>

<item 4>
List of The Flash episodes
She awakens , but in the guise of Killer Frost , and starts attacking the group with her ice powers . 65 19 `` The Once and Future Flash '' Tom Cavanagh Carina
Adly MacKenzie April 25 , 2017 ( 2017 - 04 - 25 ) T27. 13119 2.67 Killer Frost destroys the necklace . Barry travels to 2024 , when he learns that Cisco lost
his powers after Killer Frost shattered his hands and forced him to use mechanical prosthetics , H.R. has become a successful novelist , Julian works at Iron
Heights tending to Killer Frost , Wally is catatonic with a shattered spine , Joe is depressed , and future Barry is a recluse hiding at S.T.A.R. Labs . In his
absence , Top and Mirror Master have taken over Central City . Barry fails to learn Savitar 's identity . Cisco secretly uses a device to prevent Barry from
returning to the past , hoping he will put things right . Barry rounds up Julian , Joe , and H.R. , reuniting Team Flash .
</item 4>

<item 5>
List of The Flash episodes
The team identifies the killer as Kyle Nimbus , discovering that Nimbus does not control gases , but transforms his body into them . The team learns that Joe ,
the lead detective in the original case , is Nimbus ' next target . Barry races to Iron Heights Prison to save Joe 's life , forcing Nimbus to overexert himself
so that he can apprehend him . The team locks Nimbus into a cell they have made . In a flashback to when the accelerator explodes , Wells is seen going into his
hidden room and viewing a surveillance video of Barry getting struck by lightning in his lab . `` Going Rogue '' Glen Winter Geoff Johns & Kai Yu Wu October 28
, 2014 ( 2014 - 10 - 28 ) 3J5354 3.53 Wells begins testing Barry 's powers by having him perform multiple tasks at superspeed . In the middle of the tests , a
group of men attempt to hijack an armored truck carrying a diamond . Barry races over and stops the crime , as well as identifying Leonard Snart from a set of
police mugshots . Felicity Smoak arrives to check on Barry , after learning that he woke from his coma .
</item 5>

<item 6>
List of The Flash episodes
13406 2.46 76 7 `` Therefore I Am '' David McWhirter Eric Wallace & Thomas Pound November 21 , 2017 ( 2017 - 11 - 21 ) T27. 13407 2.20 77 8 `` Crisis on Earth -
X , Part 3 '' Dermott Downs Story by : Andrew Kreisberg & Marc Guggenheim Teleplay by : Todd Helbing November 28 , 2017 ( 2017 - 11 - 28 ) T27. 13408 2.82 78 9
`` Do n't Run '' Stefan Pleszczynski Sam Chalsen & Judalina Neira December 5 , 2017 ( 2017 - 12 - 05 ) T27. 13409 2.22 79 10 `` The Trial of The Flash '' Philip
Chipera Lauren Certo & Kristen Kim January 16 , 2018 ( 2018 - 01 - 16 ) T27.
</item 6>

<item 7>
List of The Flash episodes
10 10 `` Revenge of the Rogues '' Nick Copus Kai Yu Wu & Geoff Johns January 20 , 2015 ( 2015 - 01 - 20 ) 3J5360 3.87 As Barry works on improving his speed
through various training exercises , Leonard Snart returns to Central City with the cold gun and a new partner , Mick Rory , to set a trap for the Flash . Barry
discovers his plan , and agrees with Wells not to engage Snart in the hope that he goes away and no one gets hurt like the last time . Snart and Rory , who now
has a gun that can emit absolute hot temperatures , kidnap Caitlin to force Barry out of hiding . Cisco and Barry find a way to defeat Snart and Rory . The
Flash faces the duo in the city for a showdown , exposing himself to the public . Barry eventually gets them to cross their streams with Eddie 's help ,
successfully damaging the weapons and disabling the pair , who are arrested and the guns delivered to S.T.A.R. Labs . While in transport to Iron Heights , Snart
and Rory are broken out by Snart 's sister .
</item 7>

<item 8>
List of The Flash episodes
Meanwhile , Caitlin and Harry create a serum that will temporarily increase Barry 's speed so that he can defeat Zoom . Jay initially refuses to test the serum
, but changes his mind to save Harry when the latter is shot by an unaware Patty , whom Joe later informs about the truth . However , Jay advises against using
the serum on Barry . This episode begins a crossover event that concludes on Arrow season 4 episode 8 . The two episodes also set up Legends of Tomorrow . 32 9
`` Running to Stand Still '' Kevin Tancharoen Andrew Kreisberg December 8 , 2015 ( 2015 - 12 - 08 ) 3J5659 3.55 Mardon breaks James Jesse and Snart out of Iron
Heights in an effort to team up to kill the Flash . Snart declines and alerts Barry . Jesse and Mardon place bombs hidden in Christmas gifts throughout the city
, threatening to set them off in family homes if Barry does not sacrifice himself .
</item 8>

<item 9>
List of The Flash episodes
Wells and Jesse return to Earth - 2 with Jay , who plans to return to Earth - 3 from there . Barry , still feeling broken and defeated , travels back in time
and stops Thawne from killing Nora . Season 3 ( 2016 -- 17 ) ( edit ) No . overall No. in season Title Directed by Written by Original air date Prod . code U.S.
viewers ( millions ) 47 `` Flashpoint '' Jesse Warn Story by : Greg Berlanti & Andrew Kreisberg Teleplay by : Andrew Kreisberg & Brooke Roberts October 4 , 2016
( 2016 - 10 - 04 ) T27. 13101 3.17 After preventing the murder of Nora Allen , Barry returns with Eobard Thawne to the present and imprisons him in a cage that
dampens his speed . In the new timeline , which Thawne dubs `` Flashpoint '' , both of Barry 's parents are alive ; Joe has a poor relationship with Wally and
Iris and is chronically in trouble at work ; Cisco is a billionaire tech magnate ; and Caitlin is a pediatric ophthalmologist .
</item 9>

<item 10>
List of The Flash episodes
8 8 `` Flash vs. Arrow '' Glen Winter Story by : Greg Berlanti & Andrew Kreisberg Teleplay by : Ben Sokolowski & Brooke Eikmeier December 2 , 2014 ( 2014 - 12 -
02 ) 3J5358 4.34 Eddie proposes a task force to hunt down the Flash . A new metahuman , Roy Bivolo , shows up with the ability to send people into an
uncontrollable rage , and uses his ability to rob a bank . Oliver Queen informs Barry that he and his team are tracking a killer who uses lethal boomerangs .
Barry and Oliver agree to team - up and catch each other 's targets . Barry decides to go after Bivolo by himself . Bivolo uses his abilities on Barry ; but
because of Barry 's powers it makes the effects last longer . Oliver tries to stop Barry , and the two engage in a fight until Wells and Joe use colored strobe
light to reset Barry 's emotional state . Afterward , Barry and Oliver capture Bivolo and place him in the prison at S.T.A.R. Labs .
</item 10>

<item 11>
List of The Flash episodes
21 21 `` Grodd Lives '' Dermott Downs Grainne Godfree & Kai Yu Wu May 5 , 2015 ( 2015 - 05 - 05 ) 3J5371 3.62 While looking for Eddie and Eobard , Barry heads
to stop a robbery at the gold reserve . When Barry confronts the would - be thief , they are both disoriented by an unknown psychological attack . Back at
S.T.A.R. Labs , Iris confronts Barry about being the Flash . He is able to stop the thief , who turns out to be Eiling , whose mind is revealed to be controlled
by Grodd . With a lead from Iris , Barry , Joe and Cisco head into the sewers to look for Grodd . The trio realize that Grodd is getting smarter and larger ,
and during an attack , Joe is kidnapped by Grodd . Cisco and Caitlin build Barry a device that will prevent Grodd 's effect . It works , but the device gets
damaged in a fight . Barry is able to fight off Grodd 's psychic attack and trick him into jumping in front of an on - coming train .
</item 11>

<item 12>
List of The Flash episodes
13410 2.51 80 11 `` The Elongated Knight Rises '' Alexandra La Roche Sterling Gates & Thomas Pound January 23 , 2018 ( 2018 - 01 - 23 ) T27. 13411 2.12 81 12 ``
Honey , I Shrunk Team Flash '' Chris Peppe Sam Chalsen & Judalina Neira January 30 , 2018 ( 2018 - 01 - 30 ) T27. 13412 2.60 82 13 `` True Colors '' Tara Nicole
Weyr Jonathan Butler & Gabriel Garza February 6 , 2018 ( 2018 - 02 - 06 ) T27. 13413 2.28 83 14 `` Subject 9 '' Ralph Hemecker Mike Alber & Gabe Snyder February
27 , 2018 ( 2018 - 02 - 27 ) T27. 13414 2.12 84 15 `` Enter Flashtime '' Gregory Smith Todd Helbing & Sterling Gates March 6 , 2018 ( 2018 - 03 - 06 ) T27.
</item 12>

<item 13>
List of The Flash episodes
List of the Flash episodes - wikipedia List of the Flash episodes Jump to : navigation , search For the episodes from the 1990 series , see The Flash ( 1990 TV
series ) § Episodes . The Flash is an American action television series developed by Greg Berlanti , Andrew Kreisberg , and Geoff Johns , airing on The CW . It
is based on the DC Comics character Barry Allen / Flash , a costumed crimefighter with the power to move at superhuman speeds . It is a spin - off from Arrow ,
existing in the same fictional universe . The series follows Barry Allen , portrayed by Grant Gustin , a crime scene investigator who gains superhuman speed ,
which he uses to fight criminals , including others who have also gained superhuman abilities . The Flash was renewed in March 2016 for a third season , which
premiered on October 4 , 2016 . On January 8 , 2017 , The CW renewed the series for a fourth season , which premiered on October 10 , 2017 . As of April 24 ,
2018 , 88 episodes of The Flash have aired . Contents ( hide ) 1 Series overview 2 Episodes 2.
</item 13>

<item 14>
List of The Flash episodes
`` Red Faced '' `` Human for a Day '' `` Hostile Takeover '' `` Blood Bonds '' `` Childish Things '' `` Strange Visitor from Another Planet '' `` Bizarro '' ``
For the Girl Who Has Everything '' `` Truth , Justice and the American Way '' `` Solitude '' `` Falling '' `` Manhunter '' `` Worlds Finest '' `` Myriad '' ``
Better Angels '' `` The Adventures of Supergirl '' `` Medusa '' `` Nevertheless , She Persisted '' Characters Legends of Tomorrow Episodes Characters Animated
series Vixen Freedom Fighters : The Ray Constantine : City of Demons Other Arrowverse cast members Crossovers `` Flash vs. Arrow '' `` Heroes Join Forces '' ``
Invasion ! ''
</item 14>

<item 15>
List of The Flash episodes
13415 2.04 85 16 `` Run , Iris , Run '' Harry Jierjian Eric Wallace March 13 , 2018 ( 2018 - 03 - 13 ) T27. 13416 2.09 86 17 `` Null and Annoyed '' Kevin Smith
Lauren Certo & Kristen Kim April 10 , 2018 ( 2018 - 04 - 10 ) T27. 13417 1.82 87 18 `` Lose Yourself '' Hanelle Culpepper Jonathan Butler & Gabriel Garza April
17 , 2018 ( 2018 - 04 - 17 ) T27.
</item 15>

<item 16>
List of The Flash episodes
13401 2.84 71 `` Mixed Signals '' Alexandra La Roche Jonathan Butler & Gabriel Garza October 17 , 2017 ( 2017 - 10 - 17 ) T27. 13402 2.54 72 `` Luck Be a Lady
'' Armen V. Kevorkian Sam Chalsen & Judalina Neira October 24 , 2017 ( 2017 - 10 - 24 ) T27. 13403 2.62 73 `` Elongated Journey Into Night '' Tom Cavanagh
Sterling Gates & Thomas Pound October 31 , 2017 ( 2017 - 10 - 31 ) T27. 13404 1.99 74 5 `` Girls Night Out '' Laura Belsey Lauren Certo & Kristen Kim November 7
, 2017 ( 2017 - 11 - 07 ) T27. 13405 2.38 75 6 `` When Harry Met Harry ... '' Brent Crowell Jonathan Butler & Gabriel Garza November 14 , 2017 ( 2017 - 11 - 14
) T27.
</item 16>

<item 17>
List of The Flash episodes
Eiling is freed . Iris reveals her feelings for Barry , but states her choice to be with Eddie . Grodd is revealed to be safe and roaming the streets .
Meanwhile , Thawne works on a device that will allow him to return to his own time . He reveals to Eddie , Iris and Barry 's marriage in the future . Later
Thawne completes the device and is revealed to be hiding in a secret chamber inside S.T.A.R. Labs . 22 22 `` Rogue Air '' Doug Aarniokoski Aaron Helbing & Todd
Helbing May 12 , 2015 ( 2015 - 05 - 12 ) 3J5372 3.65 Cisco discovers that Eobard has been supercharging his speed through his wheelchair , which is why he is so
much faster than Barry . The particle accelerator is activated by Eobard , who has managed to repair it . The team is able to find and rescue Eddie , who ends
his relationship with Iris .
</item 17>

<item 18>
List of The Flash episodes
A trap set by Rathaway starts shredding Barry 's organs . Wells manages to disable Rathaway 's weapons . Later , Joe has Eddie start an investigation into Wells
. Rathaway , imprisoned back in the particle accelerator , reveals to Cisco that he knows where Ronnie is and how to save him . In his secret room , Wells uses
the tachyon technology to temporarily recharge his speed force energy . Meanwhile , Iris starts working as a journalist and realizes that she is hired to write
about the Flash . 12 12 `` Crazy for You '' Rob Hardy Aaron Helbing & Todd Helbing February 3 , 2015 ( 2015 - 02 - 03 ) 3J5362 3.60 A woman with the ability to
teleport to any location she can see breaks into Iron Heights and frees her boyfriend , Clay Parker . The S.T.A.R. Labs team identifies the woman as Shawna Baez
. To help Barry , Henry tracks down leads in Iron Heights and finds out that Parker owed money to a local crime boss and is planning a heist to pay it back .
</item 18>

<item 19>
List of The Flash episodes
Meanwhile , Caitlin investigates the cause of Ronnie 's transformation and finds out that the Army is covering up the incident . After Iris moves in with Eddie
, Barry decides to move back in with Joe . 11 11 `` The Sound and the Fury '' John F. Showalter Alison Schapker & Brooke Eikmeier January 27 , 2015 ( 2015 - 01
- 27 ) 3J5361 4.08 While home , Wells receives a threatening call from an unidentified person before using his super speed to save his life from an attempt .
Wells informs Barry and the team that the caller was Hartley Rathaway , a former protégé . Rathaway begins attacking his family 's business with sonic blasts ,
and after Barry stops him , Rathaway reveals that he knows a secret of Wells ' , who states that Rathaway warned him that the particle accelerator could explode
, but Wells chose to risk it for the rewards . Cisco discovers that Rathaway intentionally got caught so he could steal information from S.T.A.R. Labs that
would allow him to identify the frequency of Barry 's molecules so he can kill him .
</item 19>

<item 20>
List of The Flash episodes
13418 1.88 88 19 `` Fury Rogue '' Rachel Talalay Joshua V. Gilbert & Jeff Hersh April 24 , 2018 ( 2018 - 04 - 24 ) TBA 1.90 89 20 `` Therefore She Is '' Rob J.
Greenlea Sterling Gates & Thomas Pound May 1 , 2018 ( 2018 - 05 - 01 ) TBA TBD 90 21 `` Harry and the Harrisons '' Kevin Mock Judalina Neira & Lauren Certo May
8 , 2018 ( 2018 - 05 - 08 ) TBA TBD 91 22 `` Think Fast '' Viet Nguyen Sam Chalsen & Kristen Kim May 15 , 2018 ( 2018 - 05 - 15 ) TBA TBD 92 23 `` We Are the
Flash '' TBA TBA May 22 , 2018 ( 2018 - 05 - 22 ) TBA TBD Ratings ( edit ) Season 1 ( 2014 -- 15 ) ( edit ) No .
</item 20>
=== END ITEM id=2d86bcaa9f2a5255 ===

=== ITEM id=33feeb83b6fdaa64 ===
Gold sentences and facts:
Sentence 0:  This episode represents a milestone in the history of the series as Snowball II is killed off, which, excluding the death of Homer's mother in season 19's "Mona Leaves-a", is to date the closest thing to an actual Simpson family member actually being killed off.
  Fact 0.0: This episode is a milestone in the history of the series.
  Fact 0.1: In this episode, Snowball II is killed off.
  Fact 0.2: Homer's mother died in season 19's Mona Leaves-a.
  Fact 0.3: Excluding the death of Homer's mother, the killing of Snowball II is to date the closest thing to an actual Simpson family member being killed off.
Sentence 1: Mona Penelope Simpson (née Olsen) is a recurring fictional character in the animated television series "The Simpsons".
  Fact 1.0: Mona Penelope Simpson's maiden name is Olsen.
  Fact 1.1: Mona Penelope Simpson is a recurring fictional character.
  Fact 1.2: Mona Penelope Simpson is a character in the animated television series The Simpsons.

Retrieved items:
<item 1>
Girly Edition
"Girly Edition" is the twenty-first episode in the ninth season of the American animated television series "The Simpsons".

 It originally aired on the Fox network in the United States on April 19, 1998.

 In the episode, Lisa and Bart Simpson must co-anchor a new news program, though when Bart is seen as a more successful news anchor, Lisa becomes jealous and
seeks revenge.

 Meanwhile, in the subplot, Homer Simpson gets a monkey helper because of his laziness.

 "Girly Edition" was the first episode written by Larry Doyle and was directed by Mark Kirkland.

 Much of the subplot was inspired by the film "Monkey Shines".

 Critics gave the episode positive reviews and it was well received by Lisa's voice actress Yeardley Smith.
</item 1>

<item 2>
My Mother the Carjacker
"My Mother the Carjacker" is the second episode of "The Simpsons"<nowiki>'</nowiki> fifteenth season.

 It first aired on the Fox network in the United States on November 9, 2003.

 Homer receives a cryptic message in the newspaper informing him to come to a certain place at midnight, and soon discovers that the person who wrote the
message is his mother, Mona Simpson.

 It was written by Michael Price and directed by Nancy Kruse.

 Glenn Close makes her second of six guest spots as Homer's mother.

 It has a direct link from the season seven episode, "Mother Simpson".

 It was nominated for a Writers Guild of America Award in 2004.

 In its original run, the episode received 12.4 million viewers.
</item 2>

<item 3>
Homer Simpson, This Is Your Wife
"Homer Simpson, This Is Your Wife" is the fifteenth episode of the seventeenth season of the American animated television sitcom "The Simpsons".

 It originally aired on the Fox network in the United States on March 26, 2006, and was watched by around ten million people during that broadcast.

 In the episode, Homer signs the Simpson family up for a reality show in which the mothers of two families switch places.

 Marge gets to live with a friendly man named Charles and his perfect son, while Homer, Bart, and Lisa must spend time with Charles' strict wife Verity.
</item 3>

<item 4>
The Simpsons (season 28)
The twenty-eighth season of the animated television series "The Simpsons" began airing on Fox in the United States on September 25, 2016, and ended on May 21,
2017.

 On May 4, 2015, Fox announced that "The Simpsons" had been renewed for season 28.
</item 4>

<item 5>
Future-Drama
"Future-Drama" is the fifteenth episode of "The Simpsons"<nowiki>'</nowiki> sixteenth season.

 The 350th episode overall, it originally aired on the Fox network in the United States on April 17, 2005.

 In the episode, Bart and Lisa stumble into Professor Frink's basement, and he gives them a look into their future as teenagers as they get ready for their high
school graduation.

 Matt Selman wrote the episode, and Mike B. Anderson served as director.

 Amy Poehler and John DiMaggio guest-starred as the characters of Jenda and Bender respectively.
</item 5>

<item 6>
Grampa Simpson
Abraham Jedediah Simpson II, often known as Grampa, is a fictional character in the animated television series "The Simpsons".

 He made his first appearance in the episode entitled "Grampa and the Kids", a Simpsons short on "The Tracey Ullman Show".

 Voiced by Dan Castellaneta, he is the father of Homer Simpson and the grandfather of Bart, Lisa and Maggie Simpson.

 In the 1000th issue of "Entertainment Weekly", Grampa was selected as the Grandpa for "The Perfect TV Family".
</item 6>

<item 7>
Moe Szyslak
Morris "Moe" Szyslak is a fictional character from the American animated television series "The Simpsons".

 He is voiced by Hank Azaria and first appeared in the series premiere episode "Simpsons Roasting on an Open Fire".

 Moe is the proprietor and bartender of Moe's Tavern, a Springfield bar frequented by Homer Simpson, Barney Gumble, Carl Carlson, Lenny Leonard, Sam, Larry, and
others.
</item 7>

<item 8>
The Squirt and the Whale
"The Squirt and the Whale" is the nineteenth episode of "The Simpsons" twenty-first season.

 The 460th episode of the series overall, it originally aired on the Fox network in the United States on April 25, 2010.

 In the episode, the Simpson family attempt to save a beached whale that washed up onshore, only for it to die.
</item 8>

<item 9>
Homer Simpson
Homer Jay Simpson is a fictional character and the main protagonist of the American animated television series "The Simpsons" as the patriarch of the eponymous
family.

 He is voiced by Dan Castellaneta and first appeared on television, along with the rest of his family, in "The Tracey Ullman Show" short "Good Night" on April
19, 1987.

 Homer was created and designed by cartoonist Matt Groening while he was waiting in the lobby of James L. Brooks' office.

 Groening had been called to pitch a series of shorts based on his comic strip "Life in Hell" but instead decided to create a new set of characters.

 He named the character after his father, Homer Groening.

 After appearing for three seasons on "The Tracey Ullman Show", the Simpson family got their own series on Fox that debuted December 17, 1989.
</item 9>

<item 10>
Homer to the Max
"Homer to the Max" is the thirteenth episode of "The Simpsons"<nowiki>'</nowiki> tenth season.

 It originally aired on the Fox network in the United States on February 7, 1999.

 In the episode, Homer discovers that a new television show, "Police Cops", has a hero also named Homer Simpson.

 He is delighted with the positive attention he receives because of his name, but when the television character is rewritten from a hero to a bumbling idiot, he
is mocked and taunted, so he changes his name to "Max Power" to rid himself of the negative attention.

 Max gains new friends, and is forced into a protest to prevent a forest from being knocked down.

 In the end, he changes his name back to Homer Simpson.
</item 10>

<item 11>
Moho House
"Moho House" is the twenty first episode of the twenty-eighth season of the animated television series "The Simpsons", and the 617th episode of the series
overall.

 It aired in the United States on Fox on May 7, 2017.
</item 11>

<item 12>
Flaming Moe's
"Flaming Moe's" is the tenth episode of "The Simpsons"' third season.

 It first aired on the Fox network in the United States on November 21, 1991.

 In the episode, Homer tells Moe Szyslak of a secret alcoholic cocktail that includes cough medicine and fire that he calls "Flaming Homer".

 Moe steals the recipe from Homer, renames the drink the "Flaming Moe" and begins selling it at his tavern.

 The drink is a success and boosts business and patronage, but Homer is angry at Moe for his betrayal, and seeks revenge.
</item 12>

<item 13>
I, (Annoyed Grunt)-bot
"I, (Annoyed Grunt)-Bot", also known as ""I, D'oh-Bot"", is the ninth episode of "The Simpsons"<nowiki>'</nowiki> fifteenth season.

 It originally aired on the Fox network in the United States on January 11, 2004.

 This episode represents a milestone in the history of the series as Snowball II is killed off, which, excluding the death of Homer's mother in season 19's
"Mona Leaves-a", is to date the closest thing to an actual Simpson family member actually being killed off.
</item 13>

<item 14>
Mona Leaves-a
"Mona Leaves-a" is the nineteenth episode of "The Simpsons"<nowiki>'</nowiki> nineteenth season.

 It originally aired on the Fox network in the United States on May 11, 2008.

 The episode features the death of Homer's mother, Mona Simpson.

 Homer is reunited with his mother, Mona, but is not willing to forgive her for all the times she left him as a child.

 When she dies, a guilt-ridden Homer attempts to make it up to her by fulfilling her final wishes.

 It was written by Joel H. Cohen and directed by Mike B. Anderson and Ralph Sosa.

 Glenn Close makes her third appearance as Mona Simpson, and Lance Armstrong has a cameo as himself.
</item 14>

<item 15>
Lisa the Drama Queen
"Lisa the Drama Queen" is the ninth episode of the twentieth season of "The Simpsons".

 It originally aired on the Fox network in the United States on January 25, 2009 and guest starred Emily Blunt as Juliet.

 A special version of the end credits theme was performed by Fall Out Boy, although they do not guest star in the actual episode.

 This was the last episode in the series to be presented only in standard definition, the first regular episode to begin right after the opening credits without
a commercial break, with an episode now having four segments, and the last episode to use the original opening sequence starting from Season 2.

 Brian Kelley returns as a writer after five seasons of being absent from the show.

 The episode is very loosely based on the 1994 film "Heavenly Creatures".
</item 15>

<item 16>
The material compiles reference entries on TV episodes, series, performers, and toys. It highlights *The Simpsons* episode “Moho House” and stories involving
Moe, Mona, Lisa, Bart, and Homer; *South Park* episodes and its 2017 season premiere; and episodes or histories of *Studio 60*, *The Office*, and *Two and a
Half Men*. Other entries cover HGTV’s *Design Star*, sketch comedies *In Living Color*, *Friends of
</item 16>

<item 17>
The Simpsons Spin-Off Showcase
"The Simpsons Spin-Off Showcase" is the twenty-fourth episode of the eighth season of "The Simpsons".

 It originally aired on the Fox network in the United States on May 11, 1997.

 The episode centers on fictional pilot episodes of non-existent television series derived from "The Simpsons", and is a parody of the tendency of networks to
spin off characters from a hit series.

 As such it includes references to many different TV series.

 The first fictional spin-off is "Chief Wiggum P.I.", a cop-drama featuring Chief Wiggum and Seymour Skinner.

 The second is "The Love-matic Grampa", a sitcom featuring Moe Szyslak who receives dating advice from Abraham Simpson, whose ghost is possessing a love testing
machine.

 The final segment is "The Simpson Family Smile-Time Variety Hour", a variety show featuring the Simpson family except for Lisa, who has been replaced.
</item 17>

<item 18>
Good Night (The Simpsons short)
"Good Night" (also known as "Good Night Simpsons") is the first of forty-eight Simpsons shorts that appeared on the variety show "The Tracey Ullman Show".

 It originally aired on the Fox network in the United States on April 19, 1987, during the third episode of "The Tracey Ullman Show" and marks the first
appearance of the Simpson family — Homer, Marge, Bart, Lisa, and Maggie — on television.

 After three seasons on Tracey Ullman, the shorts would be adapted into the animated show "The Simpsons".

 "Good Night" has since been aired on the show in the episode "The Simpsons 138th Episode Spectacular" (in its entirety), along with several other Ullman
shorts, and is one of the few shorts to ever be released on DVD, being included in the Season 1 DVD set.
</item 18>

<item 19>
“Moho House,” episode 21 of *The Simpsons*’ 28th season and the series’ 617th episode, aired May 7, 2017. The material also surveys the show’s seasons,
episodes, characters, shorts, theme music, and comics. Featured stories include Moe’s stolen Flaming Homer recipe, Mona Simpson’s appearances and death, the
family’s whale rescue, and episodes centered on Lisa, Bart, Homer, and their Springfield neighbors.
</item 19>

<item 20>
Mona Simpson (The Simpsons)
Mona Penelope Simpson (née Olsen) is a recurring fictional character in the animated television series "The Simpsons".

 She has been voiced by several actresses, including Maggie Roswell, Tress MacNeille, Pamela Hayden, and most prominently, Glenn Close.

 Glenn Close's performances as Mona have been well received by critics and she was named one of the top 25 guest stars on the show by IGN.
</item 20>
=== END ITEM id=33feeb83b6fdaa64 ===
